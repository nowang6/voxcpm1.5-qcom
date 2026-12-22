---------------------------- MODULE ARLoop ----------------------------
(***************************************************************************)
(* P1.3 · ARLoop：自回归循环的轮次、stop 判定、分块提交、刷新、解码计数与        *)
(* mu/cond 版本。对照实现：tts_engine.cpp run_ar_loop（L1227～1457）、          *)
(* submit_vae_block（L333）、vae_flush（L1064）、consume_vae_task（L357）。       *)
(* 性质 R01～R17。                                                              *)
(*                                                                          *)
(* 程序序：每轮 DiT 生成一个 patch（4 个 latent 帧，7056 个采样点）→ pending+1 → *)
(* 满 N 则划分块（tail = 末帧或已预告 stop）→ stop 判定（i > minLen 且上一轮    *)
(* BaseLM 的 stop 标志为 1，break 在 LM 步之前）→ FeatEncoder/BaseLM/ResidualLM  *)
(* → 下一轮。循环出口对非空 pending 补零提交（tail）。VAE 按 FIFO 解码块。       *)
(* stop 预测每轮独立选 0/1。maxLen、minLen、N 在 Init 中非确定选取。             *)
(* 变体：M12 stop 改为 >=（R03）、M13 stop 时丢弃当前 patch（R04）、M14 跳过刷新   *)
(* （R10/R11）、M15 补零采样点计入输出（R11/R17）。本模型只有安全性质。           *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets, Common

CONSTANT MaxLenMax, MinLenMax, BlockNSet, Mutations
ASSUME MaxLenMax >= 1
ASSUME MinLenMax >= 0
ASSUME BlockNSet \subseteq {1, 2, 3} /\ BlockNSet # {}
ASSUME Mutations \subseteq {"M12", "M13", "M14", "M15"}

SamplesPerPatch == 4 * 1764                  \* patch_size × hop_length = 7056
Phases == {"Init", "RoundStart", "Appended", "StopCheck", "LMStep", "AfterLoop", "Decoding", "Done"}
ExitReasons == {"none", "stop", "max"}
ReachGoals == {"WarmupDone", "StopBeforeMax", "StopAtMax", "MaxOnly", "FullTailBlock", "StopTailBlock",
               "FlushNonEmpty", "FlushNothing", "AllDecoded", "FlushSkipped"}

VARIABLES
  phase, maxLen, minLen, n, i, lastStopFlag, stopOrigin,
  genIds, pending, blocks, consumed, decodedIds, samples, paddingSamples, warmupSamples,
  lmUpdates, exitReason, stopIndex, muSource, condSource, warmupDone, hit

Params   == <<maxLen, minLen, n>>
Counters == <<i, pending, consumed, samples, paddingSamples, warmupSamples, lmUpdates, stopIndex>>
Ids      == <<genIds, blocks, decodedIds, muSource, condSource>>
Flags    == <<lastStopFlag, stopOrigin, exitReason, warmupDone>>
vars     == <<phase, Params, Counters, Ids, Flags, hit>>

NoHit == hit' = "none"
FlattenBlocks == Flatten([k \in 1..Len(blocks) |-> blocks[k].ids])
PendingIds == SubSeq(genIds, Len(FlattenBlocks) + 1, Len(genIds))

\* tts_engine.cpp:1368 —— 只有 i 严格大于 minLen 才能触发模型停止；M12 改为 >=。
StopCond == (IF "M12" \in Mutations THEN i >= minLen ELSE i > minLen) /\ lastStopFlag = 1
\* tts_engine.cpp:1342 —— 完整块提交前按同一条件或达到上限标记尾块。
LastFrame == (i + 1 = maxLen) \/ ((IF "M12" \in Mutations THEN i >= minLen ELSE i > minLen)
                                   /\ lastStopFlag = 1)

(***************************************************************************)
(* 预热与每帧                                                                *)
(***************************************************************************)
\* prefill：首轮 mu 来自种子，cond 来自参考输入；VAE 预热的音频不进入正式输出。
Prefill ==
  /\ phase = "Init"
  /\ phase' = "RoundStart" /\ i' = 0
  /\ warmupDone' = TRUE
  /\ hit' = "WarmupDone"
  /\ UNCHANGED <<Params, pending, consumed, samples, paddingSamples, warmupSamples, lmUpdates, Ids,
                 lastStopFlag, stopOrigin, exitReason, stopIndex>>

\* DiT 生成第 i 个 patch；mu 首轮来自种子，之后来自上一轮 ResidualLM；cond 首轮来自参考，之后来自上一轮 patch。
GenPatch ==
  /\ phase = "RoundStart" /\ i < maxLen
  /\ genIds' = Append(genIds, i + 1)
  /\ pending' = pending + 1
  /\ muSource' = Append(muSource, IF i = 0 THEN "seed" ELSE "resPrev")
  /\ condSource' = Append(condSource, IF i = 0 THEN "ref" ELSE "prevPatch")
  /\ phase' = "Appended"
  /\ NoHit
  /\ UNCHANGED <<Params, i, blocks, consumed, decodedIds, samples, paddingSamples, warmupSamples, lmUpdates,
                 lastStopFlag, stopOrigin, exitReason, stopIndex, warmupDone>>

\* 满 N 确定逻辑分块，blocks 记录输出顺序。尾块的实际入队时机由 InferenceProtocol 检查。
SubmitBlock ==
  /\ phase = "Appended" /\ pending = n
  /\ blocks' = Append(blocks, [ids |-> PendingIds, tail |-> LastFrame])
  /\ pending' = 0
  /\ phase' = "StopCheck"
  /\ hit' = IF LastFrame THEN IF i + 1 = maxLen THEN "FullTailBlock" ELSE "StopTailBlock" ELSE "none"
  /\ UNCHANGED <<Params, i, genIds, consumed, decodedIds, samples, paddingSamples, warmupSamples, lmUpdates,
                 lastStopFlag, stopOrigin, exitReason, stopIndex, muSource, condSource, warmupDone>>

SkipSubmit ==
  /\ phase = "Appended" /\ pending # n
  /\ phase' = "StopCheck"
  /\ NoHit
  /\ UNCHANGED <<Params, Counters, Ids, Flags>>

\* stop 判定：读取上一轮 BaseLM 的 stop 标志；break 在 LM 步之前。M13：丢弃当前 patch。
StopCheck ==
  /\ phase = "StopCheck"
  /\ \/ /\ StopCond
        /\ exitReason' = "stop" /\ stopIndex' = i
        /\ phase' = "AfterLoop"
        /\ hit' = IF i + 1 = maxLen THEN "StopAtMax" ELSE "StopBeforeMax"
        /\ IF "M13" \in Mutations /\ pending >= 1
           THEN /\ pending' = pending - 1
                /\ genIds' = SubSeq(genIds, 1, Len(genIds) - 1)
           ELSE /\ UNCHANGED <<pending, genIds>>
        /\ UNCHANGED <<Params, i, blocks, consumed, decodedIds, samples, paddingSamples, warmupSamples,
                      lmUpdates, lastStopFlag, stopOrigin, muSource, condSource, warmupDone>>
     \/ /\ ~StopCond
        /\ phase' = "LMStep"
        /\ NoHit
        /\ UNCHANGED <<Params, Counters, Ids, Flags>>

\* FeatEncoder → BaseLM → ResidualLM：双 LM 各更新一次，BaseLM 产出下一轮的 stop 标志。
LMStep ==
  /\ phase = "LMStep"
  /\ LET last == i + 1 = maxLen IN
     /\ lmUpdates' = lmUpdates + 1
     /\ lastStopFlag' \in {0, 1}
     /\ stopOrigin' = "lm"
     /\ i' = i + 1
     /\ phase' = IF last THEN "AfterLoop" ELSE "RoundStart"
     /\ exitReason' = IF last THEN "max" ELSE exitReason
     /\ hit' = IF last THEN "MaxOnly" ELSE "none"
     /\ UNCHANGED <<Params, pending, blocks, consumed, decodedIds, samples, paddingSamples, warmupSamples,
                   genIds, stopIndex, muSource, condSource, warmupDone>>

(***************************************************************************)
(* 出口收尾：对非空 pending 补零提交（tail），VAE 按 FIFO 解码。                   *)
(***************************************************************************)
\* M14：退出时跳过剩余块刷新，pending 中的 patch 既不提交也不丢弃。
Flush ==
  /\ phase = "AfterLoop" /\ pending > 0
  /\ IF "M14" \in Mutations
     THEN /\ phase' = "Decoding"
          /\ hit' = "FlushSkipped"
          /\ UNCHANGED <<blocks, pending>>
     ELSE /\ blocks' = Append(blocks, [ids |-> PendingIds, tail |-> TRUE])
          /\ pending' = 0
          /\ phase' = "Decoding"
          /\ hit' = "FlushNonEmpty"
  /\ UNCHANGED <<Params, i, genIds, consumed, decodedIds, samples, paddingSamples, warmupSamples, lmUpdates,
                 lastStopFlag, stopOrigin, exitReason, stopIndex, muSource, condSource, warmupDone>>

FlushNothing ==
  /\ phase = "AfterLoop" /\ pending = 0
  /\ phase' = "Decoding"
  /\ hit' = "FlushNothing"
  /\ UNCHANGED <<Params, Counters, Ids, Flags>>

\* 解码一个块：只计入块内有效 patch 的采样点；补零列不进入输出（M15 把补零采样点计入）。
Decode ==
  /\ phase = "Decoding" /\ consumed < Len(blocks)
  /\ LET b == blocks[consumed + 1]
         k == Len(b.ids) IN
     /\ decodedIds' = decodedIds \o b.ids
     /\ samples' = samples + IF "M15" \in Mutations THEN SamplesPerPatch * n ELSE SamplesPerPatch * k
     /\ paddingSamples' = paddingSamples + IF "M15" \in Mutations THEN SamplesPerPatch * (n - k) ELSE 0
     /\ consumed' = consumed + 1
     /\ phase' = IF consumed + 1 = Len(blocks) THEN "Done" ELSE "Decoding"
     /\ hit' = IF consumed + 1 = Len(blocks) THEN "AllDecoded" ELSE "none"
     /\ UNCHANGED <<Params, i, pending, genIds, blocks, warmupSamples, lmUpdates, lastStopFlag, stopOrigin,
                   exitReason, stopIndex, muSource, condSource, warmupDone>>

Terminal == phase = "Done" /\ UNCHANGED vars

(***************************************************************************)
(* 规格                                                                        *)
(***************************************************************************)
Init ==
  /\ phase = "Init"
  /\ maxLen \in 1..MaxLenMax /\ minLen \in 0..MinLenMax /\ n \in BlockNSet
  /\ i = 0 /\ pending = 0 /\ consumed = 0 /\ samples = 0 /\ paddingSamples = 0 /\ warmupSamples = 0
  /\ lmUpdates = 0 /\ stopIndex = 0
  /\ genIds = <<>> /\ blocks = <<>> /\ decodedIds = <<>> /\ muSource = <<>> /\ condSource = <<>>
  /\ lastStopFlag = 0 /\ stopOrigin = "init" /\ exitReason = "none" /\ warmupDone = FALSE
  /\ hit = "none"

Next == Prefill \/ GenPatch \/ SubmitBlock \/ SkipSubmit \/ StopCheck \/ LMStep \/ Flush \/ FlushNothing
         \/ Decode \/ Terminal

Spec == Init /\ [][Next]_vars

(***************************************************************************)
(* 判定：类型、不变式（R01～R17）、可达性                                      *)
(***************************************************************************)
TypeOK ==
  /\ phase \in Phases /\ maxLen \in 1..MaxLenMax /\ minLen \in 0..MinLenMax /\ n \in BlockNSet
  /\ i \in 0..MaxLenMax /\ pending \in 0..n /\ consumed \in 0..Len(blocks)
  /\ samples \in Nat /\ paddingSamples \in Nat /\ warmupSamples \in Nat /\ lmUpdates \in 0..MaxLenMax
  /\ IsSeqOf(genIds, 1..MaxLenMax) /\ IsSeqOf(decodedIds, 1..MaxLenMax)
  /\ \A k \in 1..Len(blocks) : blocks[k].tail \in BOOLEAN /\ IsSeqOf(blocks[k].ids, 1..MaxLenMax)
  /\ IsSeqOf(muSource, {"seed", "resPrev"}) /\ IsSeqOf(condSource, {"ref", "prevPatch"})
  /\ lastStopFlag \in {0, 1} /\ stopOrigin \in {"init", "lm"} /\ exitReason \in ExitReasons
  /\ warmupDone \in BOOLEAN /\ stopIndex \in 0..MaxLenMax
  /\ hit \in ReachGoals \union {"none"}

R01 == Len(genIds) <= maxLen
R02 == /\ (stopOrigin = "init" => lastStopFlag = 0)
         /\ (stopOrigin = "lm" => lmUpdates >= 1)
R03 == exitReason = "stop" => stopIndex > minLen
R04 == exitReason = "stop" => stopIndex + 1 \in Elems(genIds)
R05 == exitReason = "stop" => Len(genIds) = stopIndex + 1
R06 == pending <= n
R07 == FlattenBlocks \o PendingIds = genIds
R08 == NoDup(genIds) /\ NoDup(decodedIds)
R09 == IsPrefix(decodedIds, genIds)
R10 == phase \in {"Decoding", "Done"} => pending = 0 /\ FlattenBlocks = genIds
R11 == phase = "Done" => samples = SamplesPerPatch * Len(genIds)
R12 == (phase = "Done" /\ Len(blocks) >= 1) =>
        (\A k \in 1..Len(blocks) : blocks[k].tail <=> k = Len(blocks))
R13 == /\ (Len(muSource) >= 1 => muSource[1] = "seed")
         /\ (\A k \in 2..Len(muSource) : muSource[k] = "resPrev")
R14 == /\ (Len(condSource) >= 1 => condSource[1] = "ref")
         /\ (\A k \in 2..Len(condSource) : condSource[k] = "prevPatch")
R15 == phase = "Done" => lmUpdates = IF exitReason = "stop" THEN Len(genIds) - 1 ELSE Len(genIds)
R16 == /\ warmupSamples = 0
         /\ samples = SamplesPerPatch * Len(decodedIds) + paddingSamples
R17 == paddingSamples = 0 /\ IsPrefix(decodedIds, genIds)

Reach_WarmupDone     == hit # "WarmupDone"
Reach_StopBeforeMax  == hit # "StopBeforeMax"
Reach_StopAtMax      == hit # "StopAtMax"
Reach_MaxOnly        == hit # "MaxOnly"
Reach_FullTailBlock  == hit # "FullTailBlock"
Reach_StopTailBlock  == hit # "StopTailBlock"
Reach_FlushNonEmpty  == hit # "FlushNonEmpty"
Reach_FlushNothing   == hit # "FlushNothing"
Reach_AllDecoded     == hit # "AllDecoded"
Reach_FlushSkipped   == hit # "FlushSkipped"
=============================================================================
=====
