---------------------------- MODULE InferenceProtocol ----------------------------
(***************************************************************************)
(* P1.4 · InferenceProtocol：AR 循环与并行 VAE 的组合协议。                    *)
(* 对照实现：tts_engine.cpp run_ar_loop（L1210～1410）、submit_vae_block        *)
(* （L340）、consume_vae_task 尾块借池（L364～387）、finish / 异常回收           *)
(* （L243～260）。性质 I01～I10、IL01～IL03。                                    *)
(*                                                                          *)
(* P0 已检查流水线内部锁与条件变量，本模型把队列抽象为容量、closed/cancel/error  *)
(* 与 join。AR 每张图的 compute 是一段 arPoolUsers 区间；VAE 仅在尾块且          *)
(* BorrowEnabled 时把 AR 线程池记入同一集合。集合允许重叠，由 I01 判定。         *)
(* DeferTail 为真时，完整尾块也在 AR 退出后由 Flush 入队。对照可在消费者等待交接。 *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets, Common

CONSTANT MaxLenMax, MinLenMax, BlockN, Capacity,
          BorrowEnabled, HandoffExplicit, DeferTail, Faults

ASSUME MaxLenMax >= 1
ASSUME MinLenMax >= 0
ASSUME BlockN \in {1, 2, 3}
ASSUME Capacity >= 1
ASSUME BorrowEnabled \in BOOLEAN
ASSUME HandoffExplicit \in BOOLEAN
ASSUME DeferTail \in BOOLEAN
ASSUME Faults \subseteq {"decode"}

Outcomes == {"running", "ok", "fail"}
ReachGoals == {"Borrow", "BorrowDuringARCompute", "DecodeFail", "UnbindBeforePropagate",
               "BorrowAfterStopTail", "MaxTail", "Flush", "Stop", "DoneOk", "FailCleanup"}
NoBlock == [id |-> 0, ids |-> <<>>, tail |-> FALSE, snap |-> 0, snapshotted |-> FALSE]
ARPCs == {"Init", "Check", "DitBegin", "DitEnd", "Snapshot", "Submit", "SubmitWait",
          "StopCheck", "FeatBegin", "FeatEnd", "BaseBegin", "BaseEnd", "ResBegin", "ResEnd",
          "Next", "Flush", "FinishClose", "FinishJoin", "FinishCheck", "Finalize",
          "CatchCancel", "CatchJoin", "CatchDestroy", "CatchRelease", "Done", "Failed"}
VPCs == {"Idle", "Borrow", "WaitHandoff", "Decode", "Unbind", "Append", "Propagate",
         "FinishAudio", "Exit", "Exited"}

VARIABLES
  pcAR, maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
  arNoMoreCompute, arHandoff,
  queue, submitted, decodedIds, closed, cancelled, error, busy, nextBlockId,
  pcV, curBlock, vaeBound, vaeThreads, workerExited, joined,
  arPoolUsers, arComputing,
  pipelineAlive, resourcesAlive, audioFinalized, outcome, successReported,
  borrowFacts, finishAudioFacts, snapshotFacts, unbindFacts, liveVersion,
  hit

vars == <<pcAR, maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
          arNoMoreCompute, arHandoff,
          queue, submitted, decodedIds, closed, cancelled, error, busy, nextBlockId,
          pcV, curBlock, vaeBound, vaeThreads, workerExited, joined,
          arPoolUsers, arComputing,
          pipelineAlive, resourcesAlive, audioFinalized, outcome, successReported,
          borrowFacts, finishAudioFacts, snapshotFacts, unbindFacts, liveVersion,
          hit>>

NoHit == hit' = "none"
StopCond == i > minLen /\ lastStopFlag = 1
LastFrame == (i + 1 = maxLen) \/ StopCond
FlattenSubmitted == Flatten([k \in 1..Len(submitted) |-> submitted[k].ids])
PendingIds == SubSeq(genIds, Len(FlattenSubmitted) + 1, Len(genIds))
Failed == error \/ cancelled

MakeBlock(ids, tail) ==
  [id |-> nextBlockId, ids |-> ids, tail |-> tail, snap |-> liveVersion, snapshotted |-> TRUE]

KeepARCore == UNCHANGED <<maxLen, minLen, i, lastStopFlag, genIds, kvUpdates, stopped>>
KeepPipeCore == UNCHANGED <<decodedIds, closed, cancelled, error>>
KeepVAECore == UNCHANGED <<curBlock, vaeBound, vaeThreads, workerExited, joined>>
KeepLife == UNCHANGED <<pipelineAlive, resourcesAlive, audioFinalized, outcome, successReported>>
KeepHistCore == UNCHANGED <<borrowFacts, finishAudioFacts, unbindFacts>>

(***************************************************************************)
(* AR 线程                                                                   *)
(***************************************************************************)
ARStart ==
  /\ pcAR = "Init"
  /\ pcAR' = "Check"
  /\ UNCHANGED <<maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 arNoMoreCompute, arHandoff, queue, submitted, decodedIds, closed, cancelled,
                 error, busy, nextBlockId, pcV, curBlock, vaeBound, vaeThreads, workerExited,
                 joined, arPoolUsers, arComputing, pipelineAlive, resourcesAlive, audioFinalized,
                 outcome, successReported, borrowFacts, finishAudioFacts, snapshotFacts,
                 unbindFacts, liveVersion>>
  /\ NoHit

ARCheck ==
  /\ pcAR = "Check"
  /\ pcAR' = IF Failed THEN "CatchCancel" ELSE "DitBegin"
  /\ UNCHANGED <<maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 arNoMoreCompute, arHandoff, queue, submitted, decodedIds, closed, cancelled,
                 error, busy, nextBlockId, pcV, curBlock, vaeBound, vaeThreads, workerExited,
                 joined, arPoolUsers, arComputing, pipelineAlive, resourcesAlive, audioFinalized,
                 outcome, successReported, borrowFacts, finishAudioFacts, snapshotFacts,
                 unbindFacts, liveVersion>>
  /\ NoHit

ARBegin(cur, nxt, g) ==
  /\ pcAR = cur
  /\ arComputing = "none"
  /\ pcAR' = nxt
  /\ arComputing' = g
  /\ arPoolUsers' = arPoolUsers \union {"AR"}
  /\ UNCHANGED <<maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 arNoMoreCompute, arHandoff, queue, submitted, decodedIds, closed, cancelled,
                 error, busy, nextBlockId, pcV, curBlock, vaeBound, vaeThreads, workerExited,
                 joined, pipelineAlive, resourcesAlive, audioFinalized, outcome, successReported,
                 borrowFacts, finishAudioFacts, snapshotFacts, unbindFacts, liveVersion>>
  /\ NoHit

AREndCompute(cur, nxt) ==
  /\ pcAR = cur
  /\ arComputing # "none"
  /\ pcAR' = nxt
  /\ arComputing' = "none"
  /\ arPoolUsers' = arPoolUsers \ {"AR"}
  /\ UNCHANGED <<maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 arNoMoreCompute, arHandoff, queue, submitted, decodedIds, closed, cancelled,
                 error, busy, nextBlockId, pcV, curBlock, vaeBound, vaeThreads, workerExited,
                 joined, pipelineAlive, resourcesAlive, audioFinalized, outcome, successReported,
                 borrowFacts, finishAudioFacts, snapshotFacts, unbindFacts, liveVersion>>
  /\ NoHit

ARDitBegin == ARBegin("DitBegin", "DitEnd", "DiT")

\* DiT 产出当前 patch，并刷新 live 版本；随后必须先做快照再提交。
ARDitEnd ==
  /\ pcAR = "DitEnd"
  /\ arComputing = "DiT"
  /\ pcAR' = "Snapshot"
  /\ arComputing' = "none"
  /\ arPoolUsers' = arPoolUsers \ {"AR"}
  /\ genIds' = Append(genIds, i + 1)
  /\ pending' = pending + 1
  /\ liveVersion' = liveVersion + 1
  /\ UNCHANGED <<maxLen, minLen, i, lastStopFlag, kvUpdates, stopped, arNoMoreCompute, arHandoff,
                 queue, submitted, decodedIds, closed, cancelled, error, busy, nextBlockId,
                 pcV, curBlock, vaeBound, vaeThreads, workerExited, joined, pipelineAlive,
                 resourcesAlive, audioFinalized, outcome, successReported, borrowFacts,
                 finishAudioFacts, snapshotFacts, unbindFacts>>
  /\ NoHit

ARSnapshot ==
  /\ pcAR = "Snapshot"
  /\ pcAR' = "Submit"
  /\ snapshotFacts' = snapshotFacts \union {[upto |-> Len(genIds), live |-> liveVersion]}
  /\ UNCHANGED <<maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 arNoMoreCompute, arHandoff, queue, submitted, decodedIds, closed, cancelled,
                 error, busy, nextBlockId, pcV, curBlock, vaeBound, vaeThreads, workerExited,
                 joined, arPoolUsers, arComputing, pipelineAlive, resourcesAlive, audioFinalized,
                 outcome, successReported, borrowFacts, finishAudioFacts, unbindFacts, liveVersion>>
  /\ NoHit

ARSubmit ==
  /\ pcAR = "Submit"
  /\ IF pending = BlockN /\ ~(DeferTail /\ LastFrame)
     THEN IF Failed
          THEN /\ pcAR' = "CatchCancel"
               /\ UNCHANGED <<pending, queue, submitted, nextBlockId, snapshotFacts>>
               /\ NoHit
          ELSE IF Len(queue) >= Capacity
               THEN /\ pcAR' = "SubmitWait"
                    /\ UNCHANGED <<pending, queue, submitted, nextBlockId, snapshotFacts>>
                    /\ NoHit
               ELSE /\ pcAR' = "StopCheck"
                    /\ queue' = Append(queue, MakeBlock(PendingIds, LastFrame))
                    /\ submitted' = Append(submitted, MakeBlock(PendingIds, LastFrame))
                    /\ nextBlockId' = nextBlockId + 1
                    /\ pending' = 0
                    /\ snapshotFacts' = snapshotFacts \union
                         {[id |-> nextBlockId, snapshotted |-> TRUE, live |-> liveVersion]}
                    /\ hit' = IF LastFrame /\ i + 1 = maxLen THEN "MaxTail" ELSE "none"
     ELSE /\ pcAR' = "StopCheck"
          /\ UNCHANGED <<pending, queue, submitted, nextBlockId, snapshotFacts>>
          /\ NoHit
  /\ UNCHANGED <<maxLen, minLen, i, lastStopFlag, genIds, kvUpdates, stopped, arNoMoreCompute,
                 arHandoff, decodedIds, closed, cancelled, error, busy, pcV, curBlock, vaeBound,
                 vaeThreads, workerExited, joined, arPoolUsers, arComputing, pipelineAlive,
                 resourcesAlive, audioFinalized, outcome, successReported, borrowFacts,
                 finishAudioFacts, unbindFacts, liveVersion>>

ARSubmitWait ==
  /\ pcAR = "SubmitWait"
  /\ IF Failed
     THEN /\ pcAR' = "CatchCancel"
          /\ UNCHANGED <<pending, queue, submitted, nextBlockId, snapshotFacts>>
          /\ NoHit
     ELSE /\ Len(queue) < Capacity /\ ~closed
          /\ pcAR' = "StopCheck"
          /\ queue' = Append(queue, MakeBlock(PendingIds, LastFrame))
          /\ submitted' = Append(submitted, MakeBlock(PendingIds, LastFrame))
          /\ nextBlockId' = nextBlockId + 1
          /\ pending' = 0
          /\ snapshotFacts' = snapshotFacts \union
               {[id |-> nextBlockId, snapshotted |-> TRUE, live |-> liveVersion]}
          /\ hit' = IF LastFrame /\ i + 1 = maxLen THEN "MaxTail" ELSE "none"
  /\ UNCHANGED <<maxLen, minLen, i, lastStopFlag, genIds, kvUpdates, stopped, arNoMoreCompute,
                 arHandoff, decodedIds, closed, cancelled, error, busy, pcV, curBlock, vaeBound,
                 vaeThreads, workerExited, joined, arPoolUsers, arComputing, pipelineAlive,
                 resourcesAlive, audioFinalized, outcome, successReported, borrowFacts,
                 finishAudioFacts, unbindFacts, liveVersion>>

\* 命中 stop 时 break 发生在 LM 步之前，此后 AR 不再使用线程池。
ARStopCheck ==
  /\ pcAR = "StopCheck"
  /\ IF StopCond
     THEN /\ pcAR' = "Flush"
          /\ stopped' = TRUE
          /\ arNoMoreCompute' = TRUE
          /\ arHandoff' = TRUE
          /\ hit' = "Stop"
     ELSE /\ pcAR' = "FeatBegin"
          /\ UNCHANGED <<stopped, arNoMoreCompute, arHandoff>>
          /\ NoHit
  /\ UNCHANGED <<maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, queue, submitted,
                 decodedIds, closed, cancelled, error, busy, nextBlockId, pcV, curBlock, vaeBound,
                 vaeThreads, workerExited, joined, arPoolUsers, arComputing, pipelineAlive,
                 resourcesAlive, audioFinalized, outcome, successReported, borrowFacts,
                 finishAudioFacts, snapshotFacts, unbindFacts, liveVersion>>

ARFeatBegin == ARBegin("FeatBegin", "FeatEnd", "FeatEnc")
ARFeatEnd == AREndCompute("FeatEnd", "BaseBegin")
ARBaseBegin == ARBegin("BaseBegin", "BaseEnd", "BaseLM")
ARBaseEnd == AREndCompute("BaseEnd", "ResBegin")
ARResBegin == ARBegin("ResBegin", "ResEnd", "ResidualLM")

ARResEnd ==
  /\ pcAR = "ResEnd"
  /\ arComputing = "ResidualLM"
  /\ pcAR' = "Next"
  /\ arComputing' = "none"
  /\ arPoolUsers' = arPoolUsers \ {"AR"}
  /\ kvUpdates' = kvUpdates + 1
  /\ lastStopFlag' \in {0, 1}
  /\ UNCHANGED <<maxLen, minLen, i, pending, genIds, stopped, arNoMoreCompute, arHandoff,
                 queue, submitted, decodedIds, closed, cancelled, error, busy, nextBlockId,
                 pcV, curBlock, vaeBound, vaeThreads, workerExited, joined, pipelineAlive,
                 resourcesAlive, audioFinalized, outcome, successReported, borrowFacts,
                 finishAudioFacts, snapshotFacts, unbindFacts, liveVersion>>
  /\ NoHit

ARNext ==
  /\ pcAR = "Next"
  /\ i' = i + 1
  /\ IF i + 1 = maxLen
     THEN /\ pcAR' = "Flush"
          /\ arNoMoreCompute' = TRUE
          /\ arHandoff' = TRUE
     ELSE /\ pcAR' = "Check"
          /\ UNCHANGED <<arNoMoreCompute, arHandoff>>
  /\ UNCHANGED <<maxLen, minLen, lastStopFlag, pending, genIds, kvUpdates, stopped, queue,
                 submitted, decodedIds, closed, cancelled, error, busy, nextBlockId, pcV,
                 curBlock, vaeBound, vaeThreads, workerExited, joined, arPoolUsers, arComputing,
                 pipelineAlive, resourcesAlive, audioFinalized, outcome, successReported,
                 borrowFacts, finishAudioFacts, snapshotFacts, unbindFacts, liveVersion>>
  /\ NoHit

ARFlush ==
  /\ pcAR = "Flush"
  /\ IF pending > 0
     THEN IF Failed
          THEN /\ pcAR' = "CatchCancel"
               /\ UNCHANGED <<pending, queue, submitted, nextBlockId, snapshotFacts>>
               /\ NoHit
          ELSE /\ Len(queue) < Capacity
               /\ pcAR' = "FinishClose"
               /\ queue' = Append(queue, MakeBlock(PendingIds, TRUE))
               /\ submitted' = Append(submitted, MakeBlock(PendingIds, TRUE))
               /\ nextBlockId' = nextBlockId + 1
               /\ pending' = 0
               /\ snapshotFacts' = snapshotFacts \union
                    {[id |-> nextBlockId, snapshotted |-> TRUE, live |-> liveVersion]}
               /\ hit' = IF pending = BlockN /\ Len(genIds) = maxLen THEN "MaxTail" ELSE "Flush"
     ELSE /\ pcAR' = "FinishClose"
          /\ UNCHANGED <<pending, queue, submitted, nextBlockId, snapshotFacts>>
          /\ NoHit
  /\ UNCHANGED <<maxLen, minLen, i, lastStopFlag, genIds, kvUpdates, stopped, arNoMoreCompute,
                 arHandoff, decodedIds, closed, cancelled, error, busy, pcV, curBlock, vaeBound,
                 vaeThreads, workerExited, joined, arPoolUsers, arComputing, pipelineAlive,
                 resourcesAlive, audioFinalized, outcome, successReported, borrowFacts,
                 finishAudioFacts, unbindFacts, liveVersion>>

ARFinishClose ==
  /\ pcAR = "FinishClose"
  /\ pcAR' = "FinishJoin"
  /\ closed' = TRUE
  /\ UNCHANGED <<maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 arNoMoreCompute, arHandoff, queue, submitted, decodedIds, cancelled, error,
                 busy, nextBlockId, pcV, curBlock, vaeBound, vaeThreads, workerExited, joined,
                 arPoolUsers, arComputing, pipelineAlive, resourcesAlive, audioFinalized,
                 outcome, successReported, borrowFacts, finishAudioFacts, snapshotFacts,
                 unbindFacts, liveVersion>>
  /\ NoHit

ARFinishJoin ==
  /\ pcAR = "FinishJoin"
  /\ workerExited
  /\ pcAR' = "FinishCheck"
  /\ joined' = TRUE
  /\ UNCHANGED <<maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 arNoMoreCompute, arHandoff, queue, submitted, decodedIds, closed, cancelled,
                 error, busy, nextBlockId, pcV, curBlock, vaeBound, vaeThreads, workerExited,
                 arPoolUsers, arComputing, pipelineAlive, resourcesAlive, audioFinalized,
                 outcome, successReported, borrowFacts, finishAudioFacts, snapshotFacts,
                 unbindFacts, liveVersion>>
  /\ NoHit

ARFinishCheck ==
  /\ pcAR = "FinishCheck"
  /\ pcAR' = IF Failed THEN "CatchCancel" ELSE "Finalize"
  /\ UNCHANGED <<maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 arNoMoreCompute, arHandoff, queue, submitted, decodedIds, closed, cancelled,
                 error, busy, nextBlockId, pcV, curBlock, vaeBound, vaeThreads, workerExited,
                 joined, arPoolUsers, arComputing, pipelineAlive, resourcesAlive, audioFinalized,
                 outcome, successReported, borrowFacts, finishAudioFacts, snapshotFacts,
                 unbindFacts, liveVersion>>
  /\ NoHit

ARFinalize ==
  /\ pcAR = "Finalize"
  /\ pcAR' = "Done"
  /\ outcome' = "ok"
  /\ successReported' = TRUE
  /\ resourcesAlive' = FALSE
  /\ pipelineAlive' = FALSE
  /\ hit' = "DoneOk"
  /\ UNCHANGED <<maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 arNoMoreCompute, arHandoff, queue, submitted, decodedIds, closed, cancelled,
                 error, busy, nextBlockId, pcV, curBlock, vaeBound, vaeThreads, workerExited,
                 joined, arPoolUsers, arComputing, audioFinalized, borrowFacts, finishAudioFacts,
                 snapshotFacts, unbindFacts, liveVersion>>

\* 异常路径：先取消并回收流水线，再释放工作线程依赖的资源。
ARCatchCancel ==
  /\ pcAR = "CatchCancel"
  /\ pcAR' = "CatchJoin"
  /\ cancelled' = TRUE
  /\ queue' = <<>>
  /\ busy' = FALSE
  /\ arNoMoreCompute' = TRUE
  /\ arHandoff' = TRUE
  /\ arComputing' = "none"
  /\ arPoolUsers' = arPoolUsers \ {"AR"}
  /\ UNCHANGED <<maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 submitted, decodedIds, closed, error, nextBlockId, pcV, curBlock, vaeBound,
                 vaeThreads, workerExited, joined, pipelineAlive, resourcesAlive, audioFinalized,
                 outcome, successReported, borrowFacts, finishAudioFacts, snapshotFacts,
                 unbindFacts, liveVersion>>
  /\ NoHit

ARCatchJoin ==
  /\ pcAR = "CatchJoin"
  /\ workerExited
  /\ pcAR' = "CatchDestroy"
  /\ joined' = TRUE
  /\ UNCHANGED <<maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 arNoMoreCompute, arHandoff, queue, submitted, decodedIds, closed, cancelled,
                 error, busy, nextBlockId, pcV, curBlock, vaeBound, vaeThreads, workerExited,
                 arPoolUsers, arComputing, pipelineAlive, resourcesAlive, audioFinalized,
                 outcome, successReported, borrowFacts, finishAudioFacts, snapshotFacts,
                 unbindFacts, liveVersion>>
  /\ NoHit

ARCatchDestroy ==
  /\ pcAR = "CatchDestroy"
  /\ joined
  /\ pcAR' = "CatchRelease"
  /\ pipelineAlive' = FALSE
  /\ UNCHANGED <<maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 arNoMoreCompute, arHandoff, queue, submitted, decodedIds, closed, cancelled,
                 error, busy, nextBlockId, pcV, curBlock, vaeBound, vaeThreads, workerExited,
                 joined, arPoolUsers, arComputing, resourcesAlive, audioFinalized, outcome,
                 successReported, borrowFacts, finishAudioFacts, snapshotFacts, unbindFacts,
                 liveVersion>>
  /\ NoHit

ARCatchRelease ==
  /\ pcAR = "CatchRelease"
  /\ ~pipelineAlive
  /\ pcAR' = "Failed"
  /\ resourcesAlive' = FALSE
  /\ outcome' = "fail"
  /\ successReported' = FALSE
  /\ hit' = "FailCleanup"
  /\ UNCHANGED <<maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 arNoMoreCompute, arHandoff, queue, submitted, decodedIds, closed, cancelled,
                 error, busy, nextBlockId, pcV, curBlock, vaeBound, vaeThreads, workerExited,
                 joined, arPoolUsers, arComputing, pipelineAlive, audioFinalized, borrowFacts,
                 finishAudioFacts, snapshotFacts, unbindFacts, liveVersion>>

(***************************************************************************)
(* VAE 工作线程                                                              *)
(***************************************************************************)
VIdle ==
  /\ pcV = "Idle"
  /\ (Failed \/ Len(queue) > 0 \/ closed)
  /\ IF Failed
     THEN /\ pcV' = "Exit"
          /\ NoHit
          /\ UNCHANGED <<queue, busy, curBlock>>
     ELSE IF Len(queue) > 0
          THEN /\ pcV' = "Borrow"
               /\ curBlock' = Head(queue)
               /\ queue' = Tail(queue)
               /\ busy' = TRUE
               /\ NoHit
          ELSE /\ pcV' = "FinishAudio"
               /\ NoHit
               /\ UNCHANGED <<queue, busy, curBlock>>
  /\ UNCHANGED <<pcAR, maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 arNoMoreCompute, arHandoff, submitted, decodedIds, closed, cancelled, error,
                 nextBlockId, vaeBound, vaeThreads, workerExited, joined, arPoolUsers, arComputing,
                 pipelineAlive, resourcesAlive, audioFinalized, outcome, successReported,
                 borrowFacts, finishAudioFacts, snapshotFacts, unbindFacts, liveVersion>>

VBorrow ==
  /\ pcV = "Borrow"
  /\ IF curBlock.tail /\ BorrowEnabled
     THEN IF HandoffExplicit /\ ~arHandoff
          THEN /\ pcV' = "WaitHandoff"
               /\ NoHit
               /\ UNCHANGED <<vaeBound, vaeThreads, arPoolUsers, borrowFacts>>
          ELSE /\ pcV' = "Decode"
               /\ vaeBound' = TRUE
               /\ vaeThreads' = "ar"
               /\ arPoolUsers' = arPoolUsers \union {"VAE"}
               /\ borrowFacts' = borrowFacts \union
                    {[arNoMoreCompute |-> arNoMoreCompute,
                      arComputing |-> arComputing,
                      arHandoff |-> arHandoff,
                      tail |-> curBlock.tail,
                      stopped |-> stopped]}
               /\ hit' = IF "AR" \in arPoolUsers THEN "BorrowDuringARCompute"
                         ELSE IF stopped THEN "BorrowAfterStopTail" ELSE "Borrow"
     ELSE /\ pcV' = "Decode"
          /\ NoHit
          /\ UNCHANGED <<vaeBound, vaeThreads, arPoolUsers, borrowFacts>>
  /\ UNCHANGED <<pcAR, maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 arNoMoreCompute, arHandoff, queue, submitted, decodedIds, closed, cancelled,
                 error, busy, nextBlockId, curBlock, workerExited, joined,
                 arComputing, pipelineAlive, resourcesAlive, audioFinalized, outcome,
                 successReported, finishAudioFacts, snapshotFacts, unbindFacts, liveVersion>>

VWaitHandoff ==
  /\ pcV = "WaitHandoff"
  /\ arHandoff
  /\ pcV' = "Borrow"
  /\ UNCHANGED <<pcAR, maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 arNoMoreCompute, arHandoff, queue, submitted, decodedIds, closed, cancelled,
                 error, busy, nextBlockId, curBlock, vaeBound, vaeThreads, workerExited, joined,
                 arPoolUsers, arComputing, pipelineAlive, resourcesAlive, audioFinalized, outcome,
                 successReported, borrowFacts, finishAudioFacts, snapshotFacts, unbindFacts,
                 liveVersion>>
  /\ NoHit

VDecodeOk ==
  /\ pcV = "Decode"
  /\ pcV' = IF vaeBound THEN "Unbind" ELSE "Append"
  /\ UNCHANGED <<pcAR, maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 arNoMoreCompute, arHandoff, queue, submitted, decodedIds, closed, cancelled,
                 error, busy, nextBlockId, curBlock, vaeBound, vaeThreads, workerExited, joined,
                 arPoolUsers, arComputing, pipelineAlive, resourcesAlive, audioFinalized, outcome,
                 successReported, borrowFacts, finishAudioFacts, snapshotFacts, unbindFacts,
                 liveVersion>>
  /\ NoHit

VDecodeThrow ==
  /\ pcV = "Decode"
  /\ "decode" \in Faults
  /\ pcV' = IF vaeBound THEN "Unbind" ELSE "Propagate"
  /\ error' = TRUE
  /\ hit' = "DecodeFail"
  /\ UNCHANGED <<pcAR, maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 arNoMoreCompute, arHandoff, queue, submitted, decodedIds, closed, cancelled,
                 busy, nextBlockId, curBlock, vaeBound, vaeThreads, workerExited, joined,
                 arPoolUsers, arComputing, pipelineAlive, resourcesAlive, audioFinalized, outcome,
                 successReported, borrowFacts, finishAudioFacts, snapshotFacts, unbindFacts,
                 liveVersion>>

VUnbind ==
  /\ pcV = "Unbind"
  /\ vaeBound
  /\ vaeBound' = FALSE
  /\ vaeThreads' = "vae"
  /\ arPoolUsers' = arPoolUsers \ {"VAE"}
  /\ pcV' = IF error THEN "Propagate" ELSE "Append"
  /\ unbindFacts' = unbindFacts \union {[beforePropagate |-> ~error \/ error, threads |-> "vae"]}
  /\ hit' = IF error THEN "UnbindBeforePropagate" ELSE "none"
  /\ UNCHANGED <<pcAR, maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 arNoMoreCompute, arHandoff, queue, submitted, decodedIds, closed, cancelled,
                 error, busy, nextBlockId, curBlock, workerExited, joined, arComputing,
                 pipelineAlive, resourcesAlive, audioFinalized, outcome, successReported,
                 borrowFacts, finishAudioFacts, snapshotFacts, liveVersion>>

VAppend ==
  /\ pcV = "Append"
  /\ pcV' = "Idle"
  /\ decodedIds' = decodedIds \o curBlock.ids
  /\ busy' = FALSE
  /\ curBlock' = NoBlock
  /\ UNCHANGED <<pcAR, maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 arNoMoreCompute, arHandoff, queue, submitted, closed, cancelled, error,
                 nextBlockId, vaeBound, vaeThreads, workerExited, joined, arPoolUsers, arComputing,
                 pipelineAlive, resourcesAlive, audioFinalized, outcome, successReported,
                 borrowFacts, finishAudioFacts, snapshotFacts, unbindFacts, liveVersion>>
  /\ NoHit

VPropagate ==
  /\ pcV = "Propagate"
  /\ error
  /\ ~vaeBound
  /\ pcV' = "Exit"
  /\ cancelled' = TRUE
  /\ queue' = <<>>
  /\ busy' = FALSE
  /\ UNCHANGED <<pcAR, maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 arNoMoreCompute, arHandoff, submitted, decodedIds, closed, error, nextBlockId,
                 curBlock, vaeBound, vaeThreads, workerExited, joined, arPoolUsers, arComputing,
                 pipelineAlive, resourcesAlive, audioFinalized, outcome, successReported,
                 borrowFacts, finishAudioFacts, snapshotFacts, unbindFacts, liveVersion>>
  /\ NoHit

VFinishAudio ==
  /\ pcV = "FinishAudio"
  /\ closed /\ Len(queue) = 0 /\ ~busy
  /\ pcV' = "Exit"
  /\ audioFinalized' = TRUE
  /\ finishAudioFacts' = finishAudioFacts \union
       {[drained |-> Len(decodedIds) = Len(FlattenSubmitted) /\ pending = 0]}
  /\ UNCHANGED <<pcAR, maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 arNoMoreCompute, arHandoff, queue, submitted, decodedIds, closed, cancelled,
                 error, busy, nextBlockId, curBlock, vaeBound, vaeThreads, workerExited, joined,
                 arPoolUsers, arComputing, pipelineAlive, resourcesAlive, outcome, successReported,
                 borrowFacts, snapshotFacts, unbindFacts, liveVersion>>
  /\ NoHit

VExit ==
  /\ pcV = "Exit"
  /\ pcV' = "Exited"
  /\ workerExited' = TRUE
  /\ vaeBound' = FALSE
  /\ vaeThreads' = "vae"
  /\ arPoolUsers' = arPoolUsers \ {"VAE"}
  /\ UNCHANGED <<pcAR, maxLen, minLen, i, lastStopFlag, pending, genIds, kvUpdates, stopped,
                 arNoMoreCompute, arHandoff, queue, submitted, decodedIds, closed, cancelled,
                 error, busy, nextBlockId, curBlock, joined, arComputing, pipelineAlive,
                 resourcesAlive, audioFinalized, outcome, successReported, borrowFacts,
                 finishAudioFacts, snapshotFacts, unbindFacts, liveVersion>>
  /\ NoHit

Terminal == (pcAR \in {"Done", "Failed"}) /\ UNCHANGED vars

ARStep ==
  ARStart \/ ARCheck \/ ARDitBegin \/ ARDitEnd \/ ARSnapshot \/ ARSubmit \/ ARSubmitWait
  \/ ARStopCheck \/ ARFeatBegin \/ ARFeatEnd \/ ARBaseBegin \/ ARBaseEnd \/ ARResBegin
  \/ ARResEnd \/ ARNext \/ ARFlush \/ ARFinishClose \/ ARFinishJoin \/ ARFinishCheck
  \/ ARFinalize \/ ARCatchCancel \/ ARCatchJoin \/ ARCatchDestroy \/ ARCatchRelease

VStep ==
  VIdle \/ VBorrow \/ VWaitHandoff \/ VDecodeOk \/ VDecodeThrow \/ VUnbind \/ VAppend
  \/ VPropagate \/ VFinishAudio \/ VExit

Next == ARStep \/ VStep \/ Terminal

Init ==
  /\ pcAR = "Init"
  /\ maxLen \in 1..MaxLenMax
  /\ minLen \in 0..MinLenMax
  /\ i = 0 /\ lastStopFlag = 0 /\ pending = 0 /\ genIds = <<>> /\ kvUpdates = 0
  /\ stopped = FALSE /\ arNoMoreCompute = FALSE /\ arHandoff = FALSE
  /\ queue = <<>> /\ submitted = <<>> /\ decodedIds = <<>>
  /\ closed = FALSE /\ cancelled = FALSE /\ error = FALSE /\ busy = FALSE /\ nextBlockId = 1
  /\ pcV = "Idle" /\ curBlock = NoBlock /\ vaeBound = FALSE /\ vaeThreads = "vae"
  /\ workerExited = FALSE /\ joined = FALSE
  /\ arPoolUsers = {} /\ arComputing = "none"
  /\ pipelineAlive = TRUE /\ resourcesAlive = TRUE /\ audioFinalized = FALSE
  /\ outcome = "running" /\ successReported = FALSE
  /\ borrowFacts = {} /\ finishAudioFacts = {} /\ snapshotFacts = {} /\ unbindFacts = {}
  /\ liveVersion = 0 /\ hit = "none"

Fairness ==
  /\ WF_vars(ARStep)
  /\ WF_vars(VStep)
  /\ WF_vars(VDecodeOk \/ VDecodeThrow)

Spec == Init /\ [][Next]_vars /\ Fairness

(***************************************************************************)
(* 判定                                                                      *)
(***************************************************************************)
TypeOK ==
  /\ pcAR \in ARPCs /\ pcV \in VPCs
  /\ maxLen \in 1..MaxLenMax /\ minLen \in 0..MinLenMax
  /\ i \in 0..MaxLenMax /\ lastStopFlag \in {0, 1} /\ pending \in 0..BlockN
  /\ IsSeqOf(genIds, 1..MaxLenMax) /\ IsSeqOf(decodedIds, 1..MaxLenMax)
  /\ kvUpdates \in 0..MaxLenMax
  /\ stopped \in BOOLEAN /\ arNoMoreCompute \in BOOLEAN /\ arHandoff \in BOOLEAN
  /\ closed \in BOOLEAN /\ cancelled \in BOOLEAN /\ error \in BOOLEAN /\ busy \in BOOLEAN
  /\ nextBlockId \in Nat
  /\ vaeBound \in BOOLEAN /\ vaeThreads \in {"vae", "ar"}
  /\ workerExited \in BOOLEAN /\ joined \in BOOLEAN
  /\ arPoolUsers \subseteq {"AR", "VAE"} /\ arComputing \in {"none", "DiT", "FeatEnc", "BaseLM", "ResidualLM"}
  /\ pipelineAlive \in BOOLEAN /\ resourcesAlive \in BOOLEAN /\ audioFinalized \in BOOLEAN
  /\ outcome \in Outcomes /\ successReported \in BOOLEAN
  /\ liveVersion \in Nat
  /\ hit \in ReachGoals \union {"none"}

I01 == Cardinality(arPoolUsers) <= 1
I02 == \A r \in borrowFacts : r.arNoMoreCompute
I03 == workerExited => (~vaeBound /\ vaeThreads = "vae")
I04 == \A k \in 1..Len(submitted) : submitted[k].snapshotted
I05 == \A k \in 1..Len(submitted) : submitted[k].snapshotted /\ submitted[k].snap > 0
I06 == stopped => kvUpdates = i
I07 == \A r \in finishAudioFacts : r.drained
I08 == (~pipelineAlive \/ ~resourcesAlive) => (joined /\ workerExited)
I09 == successReported => (~error /\ ~cancelled /\ outcome = "ok")
I10 == outcome = "ok" => decodedIds = genIds

Reach_Borrow == hit # "Borrow"
Reach_BorrowDuringARCompute == hit # "BorrowDuringARCompute"
Reach_DecodeFail == hit # "DecodeFail"
Reach_UnbindBeforePropagate == hit # "UnbindBeforePropagate"
Reach_BorrowAfterStopTail == hit # "BorrowAfterStopTail"
Reach_MaxTail == hit # "MaxTail"
Reach_Flush == hit # "Flush"
Reach_Stop == hit # "Stop"
Reach_DoneOk == hit # "DoneOk"
Reach_FailCleanup == hit # "FailCleanup"

IL01 == pcAR = "Init" ~> pcAR \in {"Done", "Failed"}
IL02 == stopped ~> (audioFinalized \/ outcome = "fail")
IL03 == (closed \/ cancelled) ~> workerExited

=============================================================================
=====
