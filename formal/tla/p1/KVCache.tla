---------------------------- MODULE KVCache ----------------------------
(***************************************************************************)
(* P1.2 · KVCache：BaseLM / ResidualLM 两套 KV 缓存的槽位、写入位置、读取可见集 *)
(* 合与双进度。对照实现：src/prefill.cpp、src/models/llama-graph.cpp（Base）、   *)
(* src/residual-lm.cpp（Res）与 tts_engine.cpp run_ar_loop ⑦（L1394～1429）。    *)
(* 性质 K01～K14。                                                              *)
(*                                                                          *)
(* 槽位状态依次为 Uninit → Zeroed → Valid → Released。持久缓存在 run_prefill 内  *)
(* 清零一次，prefill 用 cpy 写入 [0,T)；单步用 set_rows 写 pos = T+i，读取用全长  *)
(* view + 前缀 mask。Base 先于 Res 提交，轮边界对齐。程序序只反映代码控制流，     *)
(* 槽位契约全部作为不变式检查；变体：M08 缓存放进 prefill arena（K11）、M09 写入   *)
(* 位置偏移一格（K02/K03）、M10 读在 V 写前（K05）、M11 跳过 Res 提交（K10）。     *)
(* 多留一格槽位 Capacity 使越界写入可表示，由 K02 捕获。本模型只有安全性质。       *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets, Common

CONSTANT T, Capacity, Faults, Mutations
ASSUME T >= 1
ASSUME Capacity >= T
ASSUME Faults \subseteq {"compute"}
ASSUME Mutations \subseteq {"M08", "M09", "M10", "M11"}

MaxRounds == Capacity - T                 \* effective_max：剩余容量即单步上限
Models == {"Base", "Res"}
Slots == 0..Capacity                      \* 多留一格表示越界
SlotState == {"Uninit", "Zeroed", "Valid", "Released"}
StepKinds == {"prefill", "step"}
Phases == {"Init", "Alloc", "Zero", "PrefillWrite", "PrefillArenaRelease", "RoundStart", "SetPosMask",
           "BaseWriteK", "BaseWriteV", "BaseRead", "BaseCommit",
           "ResWriteK", "ResWriteV", "ResRead", "ResCommit", "RoundDone", "Done", "ReleaseKV", "Terminal",
           "Cleanup"}
ComputePhases == {"BaseWriteK", "BaseWriteV", "BaseRead", "ResWriteK", "ResWriteV", "ResRead"}
ReachGoals == {"LastSlotWrite", "BaseRead", "DualProgress", "RoundDone", "AllDone", "KVInPrefillArena",
               "ComputeFail", "CleanupDone", "PrefillArenaReleased", "NoStepRounds"}
WriteFact == [m : Models, pos : Slots, kind : StepKinds, round : Nat, lenBefore : Nat, releasedAt : BOOLEAN]
ReadFact  == [m : Models, pos : Slots, mask : Nat, lenBefore : Nat, kValid : BOOLEAN, vValid : BOOLEAN,
              releasedAt : BOOLEAN]

VARIABLES
  phase, i, prefillCount, prefillArenaReleased, kvHome,
  kstate, vstate, zeroed, writer, len, maskPrefix, released,
  writeFacts, readFacts, hit

Persist == <<kstate, vstate, zeroed, writer, len, released>>
Facts   == <<writeFacts, readFacts>>
Ctrl    == <<phase, i, prefillCount, prefillArenaReleased, kvHome, maskPrefix>>
vars    == <<Ctrl, Persist, Facts, hit>>

NoHit == hit' = "none"
NoRelease == \A m \in Models : ~released[m]

(***************************************************************************)
(* 分配与清零：kv_clear 在 run_prefill 的 alloc_graph 之后、任何 tensor_set 之前。 *)
(***************************************************************************)
Alloc ==
  /\ phase = "Init"
  /\ phase' = "Zero"
  /\ kvHome' = IF "M08" \in Mutations THEN "prefillArena" ELSE "persistent"
  /\ UNCHANGED <<i, prefillCount, prefillArenaReleased, maskPrefix, Persist, Facts>>
  /\ NoHit

Zero ==
  /\ phase = "Zero"
  /\ zeroed' = [m \in Models |-> [p \in Slots |-> TRUE]]
  /\ kstate' = [m \in Models |-> [p \in Slots |-> IF p < Capacity THEN "Zeroed" ELSE "Uninit"]]
  /\ vstate' = kstate'
  /\ phase' = "PrefillWrite"
  /\ UNCHANGED <<i, prefillCount, prefillArenaReleased, kvHome, maskPrefix, writer, len, released, Facts>>
  /\ NoHit

\* prefill：一次写入两套前缀 [0,T)，长度置为 T；序列注意力读的是图内 K/V。
PrefillWrite ==
  /\ phase = "PrefillWrite" /\ NoRelease
  /\ kstate' = [m \in Models |-> [p \in Slots |-> IF p < T THEN "Valid" ELSE kstate[m][p]]]
  /\ vstate' = [m \in Models |-> [p \in Slots |-> IF p < T THEN "Valid" ELSE vstate[m][p]]]
  /\ writer' = [m \in Models |-> [p \in Slots |-> IF p < T THEN m ELSE writer[m][p]]]
  /\ len' = [m \in Models |-> T]
  /\ prefillCount' = prefillCount + 1
  /\ phase' = "PrefillArenaRelease"
  /\ UNCHANGED <<i, prefillArenaReleased, kvHome, maskPrefix, zeroed, released, Facts>>
  /\ NoHit

\* run_prefill 作用域结束：只释放图元数据；KV 在持久 buffer 不失效。
\* M08：缓存若在 prefill arena，释放后槽位变为无效。
PrefillArenaRelease ==
  /\ phase = "PrefillArenaRelease"
  /\ prefillArenaReleased' = TRUE
  /\ IF kvHome = "prefillArena"
     THEN /\ kstate' = [m \in Models |-> [p \in Slots |-> "Uninit"]]
          /\ vstate' = [m \in Models |-> [p \in Slots |-> "Uninit"]]
     ELSE /\ UNCHANGED <<kstate, vstate>>
  /\ i' = 0
  /\ phase' = IF MaxRounds = 0 THEN "Done" ELSE "RoundStart"
  /\ hit' = IF kvHome = "prefillArena" THEN "KVInPrefillArena" ELSE "PrefillArenaReleased"
  /\ UNCHANGED <<prefillCount, kvHome, maskPrefix, zeroed, writer, len, released, Facts>>

(***************************************************************************)
(* 单步：pos = T + i。先置 mask，再 Base 后 Res；每步写 K、写 V、读、提交。        *)
(***************************************************************************)
RoundStart ==
  /\ phase = "RoundStart" /\ NoRelease
  /\ phase' = "SetPosMask"
  /\ UNCHANGED <<i, prefillCount, prefillArenaReleased, kvHome, maskPrefix, Persist, Facts>>
  /\ NoHit

\* kv_mask_[pos] = 0 并推送到两套模型的 mask 张量：可见集合变为 [0, pos]。
SetPosMask ==
  /\ phase = "SetPosMask"
  /\ maskPrefix' = T + i + 1
  /\ phase' = "BaseWriteK"
  /\ UNCHANGED <<i, prefillCount, prefillArenaReleased, kvHome, Persist, Facts>>
  /\ NoHit

\* 单步写入槽位（set_rows）。基线写 pos；M09 写 pos + 1。
StepWrite(m, kOrV) ==
  /\ m \in Models /\ phase = (IF m = "Base" THEN "Base" ELSE "Res") \o (IF kOrV = "K" THEN "WriteK" ELSE "WriteV")
  /\ NoRelease
  /\ LET wp == IF "M09" \in Mutations THEN T + i + 1 ELSE T + i IN
     /\ IF kOrV = "K"
        THEN kstate' = [kstate EXCEPT ![m][wp] = "Valid"] /\ UNCHANGED vstate
        ELSE vstate' = [vstate EXCEPT ![m][wp] = "Valid"] /\ UNCHANGED kstate
     /\ writer' = [writer EXCEPT ![m][wp] = m]
     /\ writeFacts' = writeFacts \union {[m |-> m, pos |-> wp, kind |-> "step", round |-> i,
                                          lenBefore |-> len[m], releasedAt |-> released[m]]}
     /\ phase' = IF kOrV = "K" THEN (IF m = "Base" THEN "BaseWriteV" ELSE "ResWriteV")
                              ELSE (IF m = "Base" THEN "BaseRead" ELSE "ResRead")
     /\ hit' = IF wp = Capacity - 1 THEN "LastSlotWrite" ELSE "none"
     /\ UNCHANGED <<i, prefillCount, prefillArenaReleased, kvHome, maskPrefix, zeroed, len, released, readFacts>>

\* 单步注意力读取：全长 view + 前缀 mask。基线在 K、V 都写完后读取；M10 允许 V 写前读取。
StepRead(m) ==
  LET ph == IF m = "Base" THEN "BaseRead" ELSE "ResRead"
      pos == T + i IN
  /\ m \in Models
  /\ IF "M10" \in Mutations
     THEN phase \in ({ph} \union (IF m = "Base" THEN {"BaseWriteV"} ELSE {"ResWriteV"}))
     ELSE phase = ph
  /\ NoRelease
  /\ readFacts' = readFacts \union {[m |-> m, pos |-> pos, mask |-> maskPrefix, lenBefore |-> len[m],
                                      kValid |-> kstate[m][pos] = "Valid", vValid |-> vstate[m][pos] = "Valid",
                                      releasedAt |-> released[m]]}
  /\ phase' = IF m = "Base" THEN "BaseCommit" ELSE "ResCommit"
  /\ hit' = IF m = "Base" THEN "BaseRead" ELSE
            IF len["Base"] = len["Res"] + 1 THEN "DualProgress" ELSE "none"
  /\ UNCHANGED <<i, prefillCount, prefillArenaReleased, kvHome, maskPrefix, Persist, writeFacts>>

\* 提交：已提交长度推进到 pos + 1。M11：Res 阶段整体跳过，Base 提交后直接进入轮末。
StepCommit(m) ==
  /\ m \in Models /\ NoRelease
  /\ phase = IF m = "Base" THEN "BaseCommit" ELSE "ResCommit"
  /\ len' = [len EXCEPT ![m] = T + i + 1]
  /\ phase' = IF m = "Base" THEN (IF "M11" \in Mutations THEN "RoundDone" ELSE "ResWriteK") ELSE "RoundDone"
  /\ UNCHANGED <<i, prefillCount, prefillArenaReleased, kvHome, maskPrefix, kstate, vstate, zeroed, writer,
                 released, Facts>>
  /\ NoHit

RoundDone ==
  /\ phase = "RoundDone"
  /\ i' = i + 1
  /\ phase' = IF i + 1 = MaxRounds THEN "Done" ELSE "RoundStart"
  /\ hit' = IF i + 1 = MaxRounds THEN "AllDone" ELSE "RoundDone"
  /\ UNCHANGED <<prefillCount, prefillArenaReleased, kvHome, maskPrefix, Persist, Facts>>

\* 故障注入：任一计算子步失败，转入清理（禁止消费半轮结果）。
StepFail ==
  /\ "compute" \in Faults /\ phase \in ComputePhases
  /\ phase' = "Cleanup"
  /\ hit' = "ComputeFail"
  /\ UNCHANGED <<i, prefillCount, prefillArenaReleased, kvHome, maskPrefix, Persist, Facts>>

ReleaseKV ==
  /\ phase \in {"Done", "Cleanup"}
  /\ released' = [m \in Models |-> TRUE]
  /\ kstate' = [m \in Models |-> [p \in Slots |-> IF kstate[m][p] = "Valid" THEN "Released" ELSE kstate[m][p]]]
  /\ vstate' = [m \in Models |-> [p \in Slots |-> IF vstate[m][p] = "Valid" THEN "Released" ELSE vstate[m][p]]]
  /\ phase' = "Terminal"
  /\ hit' = IF phase = "Cleanup" THEN "CleanupDone" ELSE IF i = 0 /\ MaxRounds = 0 THEN "NoStepRounds" ELSE "none"
  /\ UNCHANGED <<i, prefillCount, prefillArenaReleased, kvHome, maskPrefix, zeroed, writer, len, Facts>>

Terminal == phase = "Terminal" /\ UNCHANGED vars

(***************************************************************************)
(* 规格                                                                        *)
(***************************************************************************)
Init ==
  /\ phase = "Init" /\ i = 0 /\ prefillCount = 0 /\ prefillArenaReleased = FALSE
  /\ kvHome = "persistent" /\ maskPrefix = 0
  /\ kstate = [m \in Models |-> [p \in Slots |-> "Uninit"]]
  /\ vstate = [m \in Models |-> [p \in Slots |-> "Uninit"]]
  /\ zeroed = [m \in Models |-> [p \in Slots |-> FALSE]]
  /\ writer = [m \in Models |-> [p \in Slots |-> "None"]]
  /\ len = [m \in Models |-> 0]
  /\ released = [m \in Models |-> FALSE]
  /\ writeFacts = {} /\ readFacts = {}
  /\ hit = "none"

Next == Alloc \/ Zero \/ PrefillWrite \/ PrefillArenaRelease \/ RoundStart \/ SetPosMask
         \/ (\E m \in Models : StepWrite(m, "K") \/ StepWrite(m, "V") \/ StepRead(m) \/ StepCommit(m))
         \/ StepFail \/ RoundDone \/ ReleaseKV \/ Terminal

Spec == Init /\ [][Next]_vars

(***************************************************************************)
(* 判定：类型、不变式（K01～K14）、可达性                                      *)
(***************************************************************************)
TypeOK ==
  /\ phase \in Phases /\ i \in 0..MaxRounds /\ prefillCount \in Nat
  /\ prefillArenaReleased \in BOOLEAN /\ kvHome \in {"persistent", "prefillArena"}
  /\ kstate \in [Models -> [Slots -> SlotState]] /\ vstate \in [Models -> [Slots -> SlotState]]
  /\ zeroed \in [Models -> [Slots -> BOOLEAN]]
  /\ writer \in [Models -> [Slots -> Models \union {"None"}]]
  /\ len \in [Models -> 0..Capacity] /\ maskPrefix \in 0..Capacity /\ released \in [Models -> BOOLEAN]
  /\ writeFacts \subseteq WriteFact /\ readFacts \subseteq ReadFact
  /\ hit \in ReachGoals \union {"none"}

PrefixValid(m) == \A p \in 0..(len[m] - 1) : kstate[m][p] = "Valid" /\ vstate[m][p] = "Valid"

K01 == \A m \in Models, p \in Slots : (kstate[m][p] = "Valid" \/ vstate[m][p] = "Valid") => zeroed[m][p]
K02 == \A f \in writeFacts : f.pos < Capacity
K03 == \A f \in writeFacts : f.kind = "step" => f.pos = T + f.round
K04 == \A f \in writeFacts : f.pos = f.lenBefore
K05 == \A f \in readFacts : f.kValid /\ f.vValid
K06 == \A f \in readFacts : f.mask = f.pos + 1
K07 == \A f \in readFacts : f.mask <= f.pos + 1
K08 == NoRelease => (\A m \in Models : PrefixValid(m))
K09 == len["Res"] <= len["Base"] /\ len["Base"] <= len["Res"] + 1
K10 == CASE phase \in {"RoundStart", "SetPosMask", "BaseWriteK", "BaseWriteV", "BaseRead", "BaseCommit"}
             -> len["Base"] = T + i /\ len["Res"] = T + i
          [] phase \in {"ResWriteK", "ResWriteV", "ResRead", "ResCommit"}
             -> len["Base"] = T + i + 1 /\ len["Res"] = T + i
          [] phase = "RoundDone" -> len["Base"] = T + i + 1 /\ len["Res"] = T + i + 1
          [] phase \in {"Done", "ReleaseKV"} -> len["Base"] = T + MaxRounds /\ len["Res"] = T + MaxRounds
          [] OTHER -> TRUE
K11 == prefillArenaReleased /\ phase \notin {"Init", "Alloc", "Zero", "PrefillWrite"} /\ NoRelease => (\A m \in Models : PrefixValid(m))
K12 == \A m \in Models, p \in Slots : kstate[m][p] = "Valid" => writer[m][p] = m
K13 == \A f \in writeFacts \union readFacts : ~f.releasedAt
K14 == prefillCount <= 1

Reach_LastSlotWrite        == hit # "LastSlotWrite"
Reach_AllDone              == hit # "AllDone"
Reach_BaseRead             == hit # "BaseRead"
Reach_DualProgress         == hit # "DualProgress"
Reach_RoundDone            == hit # "RoundDone"
Reach_ComputeFail          == hit # "ComputeFail"
Reach_CleanupDone          == hit # "CleanupDone"
Reach_PrefillArenaReleased == hit # "PrefillArenaReleased"
Reach_NoStepRounds         == hit # "NoStepRounds"
Reach_KVInPrefillArena     == hit # "KVInPrefillArena"
=============================================================================
=====
