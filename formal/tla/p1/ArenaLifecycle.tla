---------------------------- MODULE ArenaLifecycle ----------------------------
(***************************************************************************)
(* P1.1 · ArenaLifecycle：共享 gallocr 上各图的占用、版本与输入/输出完整性。   *)
(* 对照实现：tts/tts_engine.cpp 的 build_ar_graphs（L1119～1221）与 run_ar_loop *)
(* 的 tensor_set → compute → tensor_get 纪律（L1390～1393）。性质 A01～A12。   *)
(*                                                                          *)
(* 单 AR 线程按程序序执行：每轮 FeatEnc（可选）→ BaseLM → ResidualLM。Res 的    *)
(* res_in_f 来自 Base 的 base_fsq_hidden，res_in_e 与 Base 的 base_in 同源。   *)
(* 动作前置只反映代码控制流；arena 契约（占用、版本、必读输出、释放）全部作为   *)
(* 不变式检查。变体改程序序：M06 提前填入 res_in_e（A04），M07 跳过读取        *)
(* base_stop_logits（A05）。故障注入：compute 可失败并转入清理路径。           *)
(* 建图期与循环期分开：Reserve/Build 仅在 Init 阶段；"prefill arena 释放"只释放 *)
(* 图元数据，不改变 arena 版本与持久数据（对照 tts_engine.cpp:825 的注释）。    *)
(* 本模型只有安全性质，不含公平性。                                           *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets, Common

CONSTANT WithFeatEnc, MaxRounds, Faults, Mutations
ASSUME MaxRounds >= 1
ASSUME Faults \subseteq {"compute"}
ASSUME Mutations \subseteq {"M06", "M07"}

Base == "BaseLM"
Res  == "ResidualLM"
Feat == "FeatEnc"
Graphs == {Base, Res} \union (IF WithFeatEnc THEN {Feat} ELSE {})

InputsOf(g) == CASE g = Base -> {"base_in"} [] g = Res -> {"res_in_f", "res_in_e"}
                  [] g = Feat -> {"featenc_in"} [] OTHER -> {}
OutputsOf(g) == CASE g = Base -> {"base_fsq_hidden", "base_stop_logits"}
                   [] g = Res -> {"res_hidden", "mu_out_fused"}
                   [] g = Feat -> {"feat_curr_embed"} [] OTHER -> {}
Tensors == (UNION {InputsOf(g) : g \in Graphs}) \union (UNION {OutputsOf(g) : g \in Graphs})

FillPhase(g)    == CASE g = Feat -> "FeatFill"    [] g = Base -> "BaseFill"    [] g = Res -> "ResFill"    [] OTHER -> "None"
ComputePhase(g) == CASE g = Feat -> "FeatCompute" [] g = Base -> "BaseCompute" [] g = Res -> "ResCompute" [] OTHER -> "None"
ReadPhase(g)    == CASE g = Feat -> "FeatRead"    [] g = Base -> "BaseRead"    [] g = Res -> "ResRead"    [] OTHER -> "None"
NextAfterRead(g) == CASE g = Feat -> "BaseFill" [] g = Base -> "ResFill" [] g = Res -> "RoundDone" [] OTHER -> "None"
LoopPhases == {"RoundStart", "Running", "RoundDone"}
              \union {FillPhase(g) : g \in Graphs} \union {ComputePhase(g) : g \in Graphs}
              \union {ReadPhase(g) : g \in Graphs}
Phases == {"Init", "Build", "PrefillRelease", "Done", "Cleanup", "FreePersistent", "Terminal"} \union LoopPhases
ReachGoals == {"Built", "PrefillReleased", "SwitchOwner", "MultiInput", "RoundDone", "AllRoundsDone",
               "ComputeFail", "CleanupDone", "EarlyFill", "SkipRead", "PersistentWritten"}

VARIABLES
  phase, round, totalRounds, built, buildCount, reserved, reserveCount, prefillArenaReleased,
  arenaReleased, persistentAlive, persistentTouched,
  holders, arenaVersion, fillVersion, fillRound, inputsFilled, computeStatus, outputVersion, outputsRead,
  hit

Build0 == <<totalRounds, built, buildCount, reserved, reserveCount, prefillArenaReleased>>
Rel    == <<arenaReleased, persistentAlive, persistentTouched>>
Arena  == <<holders, arenaVersion, fillVersion, fillRound, inputsFilled, computeStatus, outputVersion, outputsRead>>
vars   == <<phase, round, totalRounds, Build0, Rel, Arena, hit>>

NoHit == hit' = "none"

(***************************************************************************)
(* 建图期：预留与建图只在 Init 阶段发生（A02/A08/A09）。                        *)
(***************************************************************************)
Reserve ==
  /\ phase = "Init"
  /\ reserved' = TRUE /\ reserveCount' = reserveCount + 1
  /\ phase' = "Build"
  /\ UNCHANGED <<round, totalRounds, built, buildCount, prefillArenaReleased, Rel, Arena>>
  /\ NoHit

Build(g) ==
  /\ g \in Graphs /\ g \notin built
  /\ phase = "Build"
  /\ built' = built \union {g}
  /\ buildCount' = [buildCount EXCEPT ![g] = @ + 1]
  /\ phase' = IF built' = Graphs THEN "PrefillRelease" ELSE "Build"
  /\ hit' = IF built' = Graphs THEN "Built" ELSE "none"
  /\ UNCHANGED <<round, totalRounds, reserved, reserveCount, prefillArenaReleased, Rel, Arena>>

\* run_prefill 作用域结束：只释放图元数据；gallocr 缓冲区复用，版本与占用不变。
ReleasePrefillArena ==
  /\ phase = "PrefillRelease"
  /\ prefillArenaReleased' = TRUE /\ round' = 1 /\ phase' = "RoundStart"
  /\ hit' = "PrefillReleased"
  /\ UNCHANGED <<totalRounds, built, buildCount, reserved, reserveCount, Rel, Arena>>

(***************************************************************************)
(* 循环期：按程序序填入输入、计算、读取输出。                                   *)
(***************************************************************************)
RoundStart ==
  /\ phase = "RoundStart"
  /\ phase' = IF WithFeatEnc THEN "FeatFill" ELSE "BaseFill"
  \* 新轮次开始：本轮尚未填入任何输入（上一轮的输入批次不再累计）。
  /\ inputsFilled' = [g \in Graphs |-> {}]
  /\ UNCHANGED <<round, Build0, Rel, holders, arenaVersion, fillVersion, fillRound, computeStatus,
                 outputVersion, outputsRead>>
  /\ NoHit

\* 本轮首次填入即占用 arena 并建立新版本；同图后续填入共享该版本。
FillInput(g, t) ==
  /\ g \in Graphs /\ t \in InputsOf(g) /\ t \notin inputsFilled[g]
  /\ phase = FillPhase(g)
  /\ LET occupy == g \notin holders
         v == IF occupy THEN arenaVersion + 1 ELSE arenaVersion
         nf == {s \in inputsFilled[g] : fillRound[g][s] = round} \union {t} IN   \* 只累计本轮已填入的输入
     /\ arenaVersion' = v
     /\ holders' = {g}
     /\ inputsFilled' = [inputsFilled EXCEPT ![g] = nf]
     /\ fillVersion' = [fillVersion EXCEPT ![g][t] = v]
     /\ fillRound' = [fillRound EXCEPT ![g][t] = round]
     /\ phase' = IF nf = InputsOf(g) THEN ComputePhase(g) ELSE FillPhase(g)
     /\ hit' = IF occupy /\ holders # {} THEN "SwitchOwner"
               ELSE IF nf = InputsOf(g) /\ Cardinality(InputsOf(g)) > 1 THEN "MultiInput" ELSE "none"
     /\ UNCHANGED <<round, Build0, Rel, computeStatus, outputVersion, outputsRead>>

\* M06：Base 填入前提前写入 res_in_e（curr_embed 此时可取），随后被 Base 的占用覆盖。
FillInputEarly ==
  /\ "M06" \in Mutations
  /\ phase = "BaseFill" /\ "res_in_e" \notin inputsFilled[Res]
  /\ arenaVersion' = arenaVersion + 1
  /\ holders' = {Res}
  /\ inputsFilled' = [inputsFilled EXCEPT ![Res] = {"res_in_e"}]
  /\ fillVersion' = [fillVersion EXCEPT ![Res]["res_in_e"] = arenaVersion']
  /\ fillRound' = [fillRound EXCEPT ![Res]["res_in_e"] = round]
  /\ phase' = "BaseFill"
  /\ hit' = "EarlyFill"
  /\ UNCHANGED <<round, Build0, Rel, computeStatus, outputVersion, outputsRead>>

\* compute 开始：前置只含程序序，不查版本；A03/A04/A10 在 Running 状态核对。
BeginCompute(g) ==
  /\ g \in Graphs
  /\ phase = ComputePhase(g) /\ reserved /\ ~arenaReleased
  /\ computeStatus' = [computeStatus EXCEPT ![g] = "Running"]
  /\ outputsRead' = [outputsRead EXCEPT ![g] = {}]   \* 新一次计算开始，上一轮输出的读取记录作废
  /\ phase' = "Running"
  /\ UNCHANGED <<round, Build0, Rel, holders, arenaVersion, fillVersion, fillRound, inputsFilled,
                 outputVersion>>
  /\ NoHit

ComputeOk(g) ==
  /\ g \in Graphs
  /\ phase = "Running" /\ computeStatus[g] = "Running"
  /\ computeStatus' = [computeStatus EXCEPT ![g] = "Ok"]
  /\ outputVersion' = [outputVersion EXCEPT ![g] = arenaVersion]
  /\ outputsRead' = [outputsRead EXCEPT ![g] = {}]
  /\ phase' = ReadPhase(g)
  /\ UNCHANGED <<round, Build0, Rel, holders, arenaVersion, fillVersion, fillRound, inputsFilled>>
  /\ NoHit

\* 故障注入：compute 返回失败，转入清理路径。
ComputeFail(g) ==
  /\ g \in Graphs
  /\ phase = "Running" /\ computeStatus[g] = "Running" /\ "compute" \in Faults
  /\ computeStatus' = [computeStatus EXCEPT ![g] = "Failed"]
  /\ phase' = "Cleanup"
  /\ hit' = "ComputeFail"
  /\ UNCHANGED <<round, Build0, Rel, holders, arenaVersion, fillVersion, fillRound, inputsFilled,
                 outputVersion, outputsRead>>

\* 读取输出。M07：Base 只读 base_fsq_hidden 即进入 Res 填入，base_stop_logits 未读。
ReadOutput(g, t) ==
  /\ g \in Graphs /\ t \in OutputsOf(g) /\ t \notin outputsRead[g]
  /\ phase = ReadPhase(g)
  /\ LET nr == outputsRead[g] \union {t}
         done == IF g = Base /\ "M07" \in Mutations
                 THEN "base_fsq_hidden" \in nr ELSE nr = OutputsOf(g) IN
     /\ outputsRead' = [outputsRead EXCEPT ![g] = nr]
     /\ phase' = IF done THEN NextAfterRead(g) ELSE ReadPhase(g)
     /\ hit' = IF done /\ g = Base /\ "M07" \in Mutations THEN "SkipRead" ELSE "none"
     /\ UNCHANGED <<round, Build0, Rel, holders, arenaVersion, fillVersion, fillRound, inputsFilled,
                    computeStatus, outputVersion>>

\* 持久缓冲区写入（KV/pos/mask）：不改变 arena 版本（A07）。
WritePersistent ==
  /\ phase \in LoopPhases /\ ~persistentTouched
  /\ persistentTouched' = TRUE
  /\ UNCHANGED <<phase, round, Build0, arenaReleased, persistentAlive, Arena>>
  /\ hit' = "PersistentWritten"

RoundDone ==
  /\ phase = "RoundDone"
  /\ round' = IF round = totalRounds THEN round ELSE round + 1
  /\ phase' = IF round = totalRounds THEN "Done" ELSE "RoundStart"
  /\ hit' = IF round = totalRounds THEN "AllRoundsDone" ELSE "RoundDone"
  /\ UNCHANGED <<Build0, Rel, Arena>>

ReleaseArena ==
  /\ phase \in {"Done", "Cleanup"}
  /\ arenaReleased' = TRUE /\ phase' = "FreePersistent"
  /\ UNCHANGED <<round, Build0, persistentAlive, persistentTouched, Arena>>
  /\ hit' = IF phase = "Cleanup" THEN "CleanupDone" ELSE "none"

FreePersistent ==
  /\ phase = "FreePersistent"
  /\ persistentAlive' = FALSE /\ phase' = "Terminal"
  /\ NoHit
  /\ UNCHANGED <<round, Build0, arenaReleased, persistentTouched, Arena>>

Terminal == phase = "Terminal" /\ UNCHANGED vars

(***************************************************************************)
(* 规格                                                                        *)
(***************************************************************************)
Init ==
  /\ phase = "Init" /\ round = 0 /\ totalRounds \in 1..MaxRounds
  /\ built = {} /\ buildCount = [g \in Graphs |-> 0]
  /\ reserved = FALSE /\ reserveCount = 0 /\ prefillArenaReleased = FALSE
  /\ arenaReleased = FALSE /\ persistentAlive = TRUE /\ persistentTouched = FALSE
  /\ holders = {} /\ arenaVersion = 0
  /\ fillVersion = [g \in Graphs |-> [t \in Tensors |-> 0]]
  /\ fillRound = [g \in Graphs |-> [t \in Tensors |-> 0]]
  /\ inputsFilled = [g \in Graphs |-> {}]
  /\ computeStatus = [g \in Graphs |-> "Idle"]
  /\ outputVersion = [g \in Graphs |-> 0]
  /\ outputsRead = [g \in Graphs |-> {}]
  /\ hit = "none"

Next == Reserve
         \/ (\E g \in Graphs : Build(g))
         \/ ReleasePrefillArena \/ RoundStart
         \/ (\E g \in Graphs : \E t \in InputsOf(g) : FillInput(g, t))
         \/ FillInputEarly
         \/ (\E g \in Graphs : BeginCompute(g))
         \/ (\E g \in Graphs : ComputeOk(g) \/ ComputeFail(g))
         \/ (\E g \in Graphs : \E t \in OutputsOf(g) : ReadOutput(g, t))
         \/ WritePersistent \/ RoundDone \/ ReleaseArena \/ FreePersistent \/ Terminal

Spec == Init /\ [][Next]_vars

(***************************************************************************)
(* 判定：类型、不变式（A01～A12）、可达性                                      *)
(***************************************************************************)
TypeOK ==
  /\ phase \in Phases /\ round \in 0..totalRounds /\ totalRounds \in 1..MaxRounds
  /\ built \subseteq Graphs /\ buildCount \in [Graphs -> Nat]
  /\ reserved \in BOOLEAN /\ reserveCount \in Nat /\ prefillArenaReleased \in BOOLEAN
  /\ arenaReleased \in BOOLEAN /\ persistentAlive \in BOOLEAN /\ persistentTouched \in BOOLEAN
  /\ holders \subseteq Graphs /\ arenaVersion \in Nat
  /\ fillVersion \in [Graphs -> [Tensors -> Nat]] /\ fillRound \in [Graphs -> [Tensors -> Nat]]
  /\ inputsFilled \in [Graphs -> SUBSET Tensors]
  /\ computeStatus \in [Graphs -> {"Idle", "Running", "Ok", "Failed"}]
  /\ outputVersion \in [Graphs -> Nat] /\ outputsRead \in [Graphs -> SUBSET Tensors]
  /\ hit \in ReachGoals \union {"none"}

A01 == Cardinality(holders) <= 1
A02 == (\E g \in Graphs : inputsFilled[g] # {}) => reserved
A03 == \A g \in Graphs : computeStatus[g] = "Running" => InputsOf(g) \subseteq inputsFilled[g]
A04 == \A g \in Graphs :
        computeStatus[g] = "Running" =>
          /\ g \in holders
          /\ \A t \in InputsOf(g) : fillVersion[g][t] = arenaVersion
A05 == \A g \in Graphs :
        (OutputsOf(g) \ outputsRead[g]) # {} /\ computeStatus[g] = "Ok" =>
          /\ outputVersion[g] = arenaVersion
          /\ g \in holders
A06 == arenaReleased => \A g \in Graphs : computeStatus[g] # "Running"
A07 == prefillArenaReleased /\ ~arenaReleased => persistentAlive
A08 == \A g \in Graphs : buildCount[g] <= 1
A09 == reserveCount <= 1
A10 == \A g \in Graphs : computeStatus[g] = "Running" => \A t \in InputsOf(g) : fillRound[g][t] = round
A11 == \A g \in Graphs : outputsRead[g] # {} => computeStatus[g] = "Ok"
A12 == arenaReleased => \A g \in Graphs : computeStatus[g] # "Running"

Reach_Built           == hit # "Built"
Reach_PrefillReleased == hit # "PrefillReleased"
Reach_SwitchOwner     == hit # "SwitchOwner"
Reach_MultiInput      == hit # "MultiInput"
Reach_RoundDone       == hit # "RoundDone"
Reach_AllRoundsDone   == hit # "AllRoundsDone"
Reach_ComputeFail     == hit # "ComputeFail"
Reach_CleanupDone     == hit # "CleanupDone"
Reach_EarlyFill       == hit # "EarlyFill"
Reach_SkipRead        == hit # "SkipRead"
Reach_PersistentWritten == hit # "PersistentWritten"
=============================================================================
=====
