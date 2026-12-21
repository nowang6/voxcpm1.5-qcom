---------------------------- MODULE VaePipeline ----------------------------
(***************************************************************************)
(* P0 · VaePipeline：单生产者/单消费者流水线的调度、资源生命周期与数据完整性。*)
(* 对照实现：inference/tts/vae_pipeline.{h,cpp}；性质编号见 docs/properties.md。 *)
(*                                                                          *)
(* 线程：P = 调用方（submit / wait_idle / check / finish），W = 工作线程 run， *)
(* C = 独立控制者（cancel）兼析构（cancel + join + 释放，仅在 P 结束后发生）。  *)
(* 锁：lock。条件变量 changed_：w[t]，notify_all 只把 waiting 置为 woken（取得 *)
(* 重新竞争锁的资格），重新持锁是独立一步 Acquire/Wake；虚假唤醒由常量          *)
(* SpuriousWakeup 门控。回调 consume_/finish_ 在锁外执行且可抛错（Faults 注入）。*)
(* 粒度：每次 lock/unlock、wait/notify 各一步，与源码逐行对应。                  *)
(*                                                                          *)
(* 执行规则与判定分开：动作前置只反映代码控制流，性质全部是独立不变式/活性。   *)
(* 可达性：hit 记录本步刚命中的目标，Reach_X ≜ hit # "X"，配置中列出即预期违反。 *)
(* 变体：Mutations 中的 Mxx 在对应动作里替换一个行为，判定保持不变。            *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets, Common

CONSTANT Capacity, TaskCount, Faults, SpuriousWakeup,
          MaxWaitIdleCalls, MaxCheckCalls, MaxFinishCalls, CancelEnabled, Mutations

ASSUME Capacity >= 1
ASSUME TaskCount >= 0
ASSUME Faults \subseteq {"consume", "finish"}
ASSUME Mutations \subseteq {"M01", "M02", "M03", "M04", "M05"}

Threads == {"P", "W", "C"}
NoHolder == "none"
NoTask == 0
Tasks == 1..TaskCount
Errors == {"consume", "finish"}
Results == {"ok", "cancelled", "closed"} \union Errors
Sites == {"submit", "idle", "check", "finish"}
ReachGoals == {"BlockedSubmit", "BackpressureWoken", "SpuriousWake", "EmptyQueueSleep",
               "CancelWhileBlocked", "CancelWhileIdleSleep", "CancelAfterQualify",
               "ConsumeFault", "FinishFault", "FinishOk", "FinishTwice", "SubmitAfterClose",
               "WaitIdleOk", "WaitIdleCancel", "WaitIdleError", "ErrorObserved", "CancelObserved", "Drained"}

VARIABLES
  \* 同步：mutex_ 持有者、changed_ 上各线程状态、三线程程序计数器
  lock, w, pcP, pcW, pcC,
  \* 任务归属：已接收 / 排队 / 在途 / 已出队 / 完成 / 丢弃 / 失败
  submitted, queue, active, started, completed, discarded, failed,
  \* 生命周期：closed_ cancelled_ error_ busy_ 退出/join/销毁、当前异常、收尾回调次数
  closed, cancelled, error, busy, workerExited, joined, destroyed, curFault, finishCbRuns,
  \* 调用预算与中止标志
  waitIdleCalls, checkCalls, finishCalls, aborted,
  \* 历史事实：取消时刻的出队数、wait_idle 返回事实、check 返回事实
  startedAtCancel, idleReturns, checkReturns,
  \* 可达性：本步刚命中的目标
  hit

Sync == <<lock, w>>
PCs == <<pcP, pcW, pcC>>
Own == <<submitted, queue, active, started, completed, discarded, failed>>
Life == <<closed, cancelled, error, busy, workerExited, joined, destroyed, curFault, finishCbRuns>>
Calls == <<waitIdleCalls, checkCalls, finishCalls, aborted>>
Hist == <<startedAtCancel, idleReturns, checkReturns>>
vars == <<Sync, PCs, Own, Life, Calls, Hist, hit>>

(***************************************************************************)
(* 判定辅助：与 vae_pipeline.cpp 的谓词逐行对应。                            *)
(***************************************************************************)
SubmitReady == cancelled \/ closed \/ Len(queue) < Capacity                 \* L31
WorkerReady == cancelled \/ closed \/ Len(queue) # 0                        \* L82
IdleReady   == cancelled \/ error # "none" \/ (Len(queue) = 0 /\ ~busy)     \* L57
IdleReadyM02 == cancelled \/ error # "none" \/ Len(queue) = 0               \* M02：漏看 busy_
IdleReadyCur == IF "M02" \in Mutations THEN IdleReadyM02 ELSE IdleReady

\* check_locked()：原始异常优先于取消错误（L18～21）；M05 颠倒优先级。
CheckResult    == IF error # "none" THEN error ELSE IF cancelled THEN "cancelled" ELSE "ok"
CheckResultM05 == IF cancelled THEN "cancelled" ELSE IF error # "none" THEN error ELSE "ok"
CheckRes == IF "M05" \in Mutations THEN CheckResultM05 ELSE CheckResult
\* submit：wait 后先 check_locked，再判 closed_ 抛 logic_error("already closed")（L32～33）。
SubmitResult == IF error # "none" THEN error
                   ELSE IF cancelled THEN "cancelled"
                   ELSE IF closed THEN "closed" ELSE "ok"

\* notify_all：只唤醒当前等待者。M01：取消路径遗漏通知。
WakeAll      == w' = [t \in Threads |-> IF w[t] = "waiting" THEN "woken" ELSE w[t]]
CancelNotify == IF "M01" \in Mutations THEN UNCHANGED w ELSE WakeAll

AfterLockP(pc) == CASE pc = "S_Lock" -> "S_Pred" [] pc = "WI_Lock" -> "WI_Pred"
                     [] pc = "F_Lock" -> "F_Hold" [] pc = "C_Lock" -> "C_Hold" [] OTHER -> pc
AfterWakeP(pc) == IF pc = "S_Wait" THEN "S_Pred" ELSE "WI_Pred"
AfterLockW(pc) == CASE pc = "W_Lock" -> "W_Loop" [] pc = "W_CatchLock" -> "W_CatchBody"
                     [] OTHER -> "W_SetBusy"

CheckFact(site, r) == [site |-> site, result |-> r, error |-> error,
                       cancelled |-> cancelled, closed |-> closed]
IdleFact(r) == [result |-> r, queueEmpty |-> Len(queue) = 0, busy |-> busy,
             inFlight |-> active # NoTask]
NoHit == hit' = "none"

(***************************************************************************)
(* 生产者 P：submit(t) / wait_idle() / check() / finish()                      *)
(***************************************************************************)
CallSubmit ==
  /\ pcP = "Idle" /\ Len(submitted) < TaskCount
  /\ pcP' = "S_Lock"
  /\ UNCHANGED <<Sync, Own, Life, Calls, Hist, pcW, pcC>>
  /\ NoHit

CallWaitIdle ==
  /\ pcP = "Idle" /\ waitIdleCalls < MaxWaitIdleCalls
  /\ pcP' = "WI_Lock" /\ waitIdleCalls' = waitIdleCalls + 1
  /\ UNCHANGED <<Sync, Own, Life, Hist, pcW, pcC, checkCalls, finishCalls, aborted>>
  /\ NoHit

CallCheck ==
  /\ pcP = "Idle" /\ checkCalls < MaxCheckCalls
  /\ pcP' = "C_Lock" /\ checkCalls' = checkCalls + 1
  /\ UNCHANGED <<Sync, Own, Life, Hist, pcW, pcC, waitIdleCalls, finishCalls, aborted>>
  /\ NoHit

CallFinish ==
  /\ pcP = "Idle" /\ finishCalls < MaxFinishCalls
  /\ pcP' = "F_Lock" /\ finishCalls' = finishCalls + 1
  /\ UNCHANGED <<Sync, Own, Life, Hist, pcW, pcC, waitIdleCalls, checkCalls, aborted>>
  /\ NoHit

\* 驱动者调用预算耗尽（或已中止）后不再调用；析构随后发生。
ProducerDone ==
  /\ pcP = "Idle"
  /\ aborted \/ (Len(submitted) = TaskCount /\ finishCalls = MaxFinishCalls)
  /\ pcP' = "Done"
  /\ UNCHANGED <<Sync, Own, Life, Calls, Hist, pcW, pcC>>
  /\ NoHit

ProducerChoice == CallSubmit \/ CallWaitIdle \/ CallCheck \/ CallFinish \/ ProducerDone

\* 首次等锁：unique_lock 构造。
PAcquire ==
  /\ lock = NoHolder
  /\ pcP \in {"S_Lock", "WI_Lock", "F_Lock", "C_Lock"}
  /\ lock' = "P" /\ pcP' = AfterLockP(pcP)
  /\ UNCHANGED <<w, Own, Life, Calls, Hist, pcW, pcC>>
  /\ NoHit

\* changed_.wait(lock, pred)：谓词为假时原子地释放锁并睡下（等待通知 ≠ 等待锁）。
SubmitPred ==
  \/ /\ pcP = "S_Pred" /\ lock = "P" /\ SubmitReady
     /\ pcP' = "S_Body"
     /\ UNCHANGED <<Sync, Own, Life, Calls, Hist, pcW, pcC>>
     /\ NoHit
  \/ /\ pcP = "S_Pred" /\ lock = "P" /\ ~SubmitReady                 \* BlockSubmit
     /\ pcP' = "S_Wait" /\ lock' = NoHolder
     /\ w' = [w EXCEPT !["P"] = "waiting"]
     /\ hit' = "BlockedSubmit"
     /\ UNCHANGED <<Own, Life, Calls, Hist, pcW, pcC>>

WaitIdlePred ==
  \/ /\ pcP = "WI_Pred" /\ lock = "P" /\ IdleReadyCur
     /\ pcP' = "WI_Body"
     /\ UNCHANGED <<Sync, Own, Life, Calls, Hist, pcW, pcC>>
     /\ NoHit
  \/ /\ pcP = "WI_Pred" /\ lock = "P" /\ ~IdleReadyCur
     /\ pcP' = "WI_Wait" /\ lock' = NoHolder
     /\ w' = [w EXCEPT !["P"] = "waiting"]
     /\ UNCHANGED <<Own, Life, Calls, Hist, pcW, pcC>>
     /\ NoHit

\* 被通知后重新竞争到锁，回到谓词复查。
WakeP ==
  /\ lock = NoHolder /\ w["P"] = "woken"
  /\ pcP \in {"S_Wait", "WI_Wait"}
  /\ lock' = "P"
  /\ w' = [w EXCEPT !["P"] = "none"]
  /\ pcP' = AfterWakeP(pcP)
  /\ hit' = IF pcP = "S_Wait" THEN "BackpressureWoken" ELSE "none"
  /\ UNCHANGED <<Own, Life, Calls, Hist, pcW, pcC>>

\* 虚假唤醒：未经通知也有资格重新竞争锁，持锁后仍须复查谓词。
SpuriousP ==
  /\ SpuriousWakeup /\ w["P"] = "waiting"
  /\ w' = [w EXCEPT !["P"] = "woken"]
  /\ hit' = "SpuriousWake"
  /\ UNCHANGED <<lock, PCs, Own, Life, Calls, Hist>>

\* submit 成功：push_back 后在锁内 notify_all（L34～43）；失败路径不改变队列。
SubmitBody ==
  LET t == Len(submitted) + 1
      r == SubmitResult IN
  /\ pcP = "S_Body" /\ lock = "P"
  /\ checkReturns' = checkReturns \union {CheckFact("submit", r)}
  /\ hit' = IF r = "closed" THEN "SubmitAfterClose" ELSE IF r = "cancelled" THEN "CancelObserved" ELSE "none"
  /\ pcP' = "Idle" /\ lock' = NoHolder
  /\ UNCHANGED <<active, started, completed, discarded, failed, Life,
                 waitIdleCalls, checkCalls, finishCalls, startedAtCancel, idleReturns, pcW, pcC>>
  /\ ( \/ /\ r = "ok"
           /\ queue' = Append(queue, t)
           /\ submitted' = Append(submitted, t)
           /\ WakeAll
           /\ aborted' = aborted
        \/ /\ r # "ok"
           /\ aborted' = TRUE
           /\ UNCHANGED <<queue, submitted, w>> )

WaitIdleBody ==
  LET r == CheckRes IN
  /\ pcP = "WI_Body" /\ lock = "P"
  /\ idleReturns' = idleReturns \union {IdleFact(r)}
  /\ checkReturns' = checkReturns \union {CheckFact("idle", r)}
  /\ hit' = IF r = "ok" THEN "WaitIdleOk" ELSE IF r = "cancelled" THEN "WaitIdleCancel" ELSE "WaitIdleError"
  /\ pcP' = "Idle" /\ lock' = NoHolder
  /\ aborted' = (aborted \/ r # "ok")
  /\ UNCHANGED <<w, Own, Life, startedAtCancel, waitIdleCalls, checkCalls, finishCalls, pcW, pcC>>

CheckBody ==
  LET r == CheckRes IN
  /\ pcP = "C_Hold" /\ lock = "P"
  /\ checkReturns' = checkReturns \union {CheckFact("check", r)}
  /\ hit' = IF r \in Errors THEN "ErrorObserved" ELSE IF r = "cancelled" THEN "CancelObserved" ELSE "none"
  /\ pcP' = "Idle" /\ lock' = NoHolder
  /\ aborted' = (aborted \/ r # "ok")
  /\ UNCHANGED <<w, Own, Life, startedAtCancel, idleReturns, waitIdleCalls, checkCalls, finishCalls, pcW, pcC>>

\* finish()：锁内置 closed_ 并通知（L46～50），锁外 join，再 check（L51～52）。
FinishClose ==
  /\ pcP = "F_Hold" /\ lock = "P"
  /\ closed' = TRUE
  /\ WakeAll
  /\ lock' = NoHolder /\ pcP' = "F_Join"
  /\ UNCHANGED <<Own, cancelled, error, busy, workerExited, joined, destroyed, curFault, finishCbRuns,
                 Calls, Hist, pcW, pcC>>
  /\ NoHit

\* if (worker_.joinable()) worker_.join()：已 join 等价于跳过。
JoinReturn ==
  /\ pcP = "F_Join"
  /\ joined \/ workerExited
  /\ joined' = TRUE /\ pcP' = "F_Check"
  /\ UNCHANGED <<Sync, Own, closed, cancelled, error, busy, workerExited, destroyed, curFault,
                 finishCbRuns, Calls, Hist, pcW, pcC>>
  /\ NoHit

\* check()：原子地取锁、check_locked、释放。
FinishCheck ==
  LET r == CheckRes IN
  /\ pcP = "F_Check" /\ lock = NoHolder
  /\ checkReturns' = checkReturns \union {CheckFact("finish", r)}
  /\ hit' = IF r # "ok" THEN (IF r \in Errors THEN "ErrorObserved" ELSE IF r = "cancelled" THEN "CancelObserved" ELSE "none")
            ELSE IF finishCalls >= 2 THEN "FinishTwice" ELSE "FinishOk"
  /\ pcP' = "Idle"
  /\ aborted' = (aborted \/ r # "ok")
  /\ UNCHANGED <<lock, w, Own, Life, startedAtCancel, idleReturns, waitIdleCalls, checkCalls, finishCalls, pcW, pcC>>

ProducerStep == SubmitPred \/ SubmitBody \/ WaitIdlePred \/ WaitIdleBody \/ CheckBody
               \/ FinishClose \/ JoinReturn \/ FinishCheck

(***************************************************************************)
(* 工作线程 W：run()（L74～103）                                              *)
(***************************************************************************)
WAcquire ==
  /\ lock = NoHolder
  /\ pcW \in {"W_Lock", "W_CatchLock", "W_SetBusy"}
  /\ lock' = "W" /\ pcW' = AfterLockW(pcW)
  /\ UNCHANGED <<w, Own, Life, Calls, Hist, pcP, pcC>>
  /\ NoHit

\* 循环顶：busy_ = false; notify_all（L80～81）。
WClearBusy ==
  /\ pcW = "W_Loop" /\ lock = "W"
  /\ busy' = FALSE
  /\ WakeAll
  /\ lock' = "W" /\ pcW' = "W_Pred"
  /\ UNCHANGED <<Own, closed, cancelled, error, workerExited, joined, destroyed, curFault, finishCbRuns,
                 Calls, Hist, pcP, pcC>>
  /\ NoHit

WPred ==
  \/ /\ pcW = "W_Pred" /\ lock = "W" /\ WorkerReady
     /\ pcW' = "W_Check"
     /\ UNCHANGED <<Sync, Own, Life, Calls, Hist, pcP, pcC>>
     /\ NoHit
  \/ /\ pcW = "W_Pred" /\ lock = "W" /\ ~WorkerReady
     /\ pcW' = "W_Wait" /\ lock' = NoHolder
     /\ w' = [w EXCEPT !["W"] = "waiting"]
     /\ hit' = IF Len(queue) = 0 THEN "EmptyQueueSleep" ELSE "none"
     /\ UNCHANGED <<Own, Life, Calls, Hist, pcP, pcC>>

WWake ==
  /\ pcW = "W_Wait" /\ lock = NoHolder /\ w["W"] = "woken"
  /\ lock' = "W"
  /\ w' = [w EXCEPT !["W"] = "none"]
  /\ pcW' = "W_Pred"
  /\ UNCHANGED <<Own, Life, Calls, Hist, pcP, pcC>>
  /\ NoHit

WSpurious ==
  /\ SpuriousWakeup /\ w["W"] = "waiting"
  /\ w' = [w EXCEPT !["W"] = "woken"]
  /\ hit' = "SpuriousWake"
  /\ UNCHANGED <<lock, PCs, Own, Life, Calls, Hist>>

\* 持锁判定（L83～84）：取消则 return（不走 finish_）；队空则 break 取得收尾资格。
\* M04：break 不再要求队空，允许在途/排队任务未完成时收尾。
WCheck ==
  \/ /\ pcW = "W_Check" /\ lock = "W" /\ cancelled
     /\ pcW' = "W_Done" /\ workerExited' = TRUE /\ lock' = NoHolder
     /\ UNCHANGED <<w, Own, closed, cancelled, error, busy, joined, destroyed, curFault, finishCbRuns,
                    Calls, Hist, pcP, pcC>>
     /\ NoHit
  \/ /\ pcW = "W_Check" /\ lock = "W" /\ ~cancelled
     /\ IF "M04" \in Mutations THEN TRUE ELSE Len(queue) = 0
     /\ pcW' = "W_FinishCb" /\ lock' = NoHolder
     /\ UNCHANGED <<w, Own, Life, Calls, Hist, pcP, pcC>>
     /\ NoHit
  \/ /\ pcW = "W_Check" /\ lock = "W" /\ ~cancelled /\ Len(queue) # 0
     /\ pcW' = "W_Pop"
     /\ UNCHANGED <<Sync, Own, Life, Calls, Hist, pcP, pcC>>
     /\ NoHit

\* 取队首（L85～89）；M03：取出与置忙之间释放锁。
WPop ==
  /\ pcW = "W_Pop" /\ lock = "W" /\ Len(queue) > 0
  /\ active' = Head(queue)
  /\ queue' = Tail(queue)
  /\ started' = Append(started, Head(queue))
  /\ pcW' = "W_SetBusy"
  /\ lock' = IF "M03" \in Mutations THEN NoHolder ELSE "W"
  /\ UNCHANGED <<w, submitted, completed, discarded, failed, Life, Calls, Hist, pcP, pcC>>
  /\ NoHit

\* busy_ = true; notify_all（L85、L90），随后解锁进入锁外回调。
WSetBusy ==
  /\ pcW = "W_SetBusy" /\ lock = "W"
  /\ busy' = TRUE
  /\ WakeAll
  /\ lock' = NoHolder /\ pcW' = "W_Consume"
  /\ UNCHANGED <<Own, closed, cancelled, error, workerExited, joined, destroyed, curFault, finishCbRuns,
                 Calls, Hist, pcP, pcC>>
  /\ NoHit

\* consume_(task) 锁外执行（L92）：正常返回或抛错（Faults 注入）。
ConsumeOk ==
  /\ pcW = "W_Consume"
  /\ completed' = Append(completed, active)
  /\ active' = NoTask
  /\ pcW' = "W_Lock"
  /\ UNCHANGED <<Sync, submitted, queue, started, discarded, failed, Life, Calls, Hist, pcP, pcC>>
  /\ NoHit

ConsumeThrow ==
  /\ pcW = "W_Consume" /\ "consume" \in Faults
  /\ failed' = failed \union {active}
  /\ curFault' = "consume"
  /\ active' = NoTask
  /\ pcW' = "W_CatchLock"
  /\ hit' = "ConsumeFault"
  /\ UNCHANGED <<Sync, submitted, queue, started, completed, discarded, closed, cancelled, error, busy,
                 workerExited, joined, destroyed, finishCbRuns, Calls, Hist, pcP, pcC>>

\* if (finish_) finish_()：锁外（L94）。
WFinishOk ==
  /\ pcW = "W_FinishCb"
  /\ finishCbRuns' = finishCbRuns + 1
  /\ pcW' = "W_Done" /\ workerExited' = TRUE
  /\ hit' = "Drained"
  /\ UNCHANGED <<Sync, Own, closed, cancelled, error, busy, joined, destroyed, curFault, Calls, Hist, pcP, pcC>>

WFinishThrow ==
  /\ pcW = "W_FinishCb" /\ "finish" \in Faults
  /\ finishCbRuns' = finishCbRuns + 1
  /\ curFault' = "finish"
  /\ pcW' = "W_CatchLock"
  /\ hit' = "FinishFault"
  /\ UNCHANGED <<Sync, Own, closed, cancelled, error, busy, workerExited, joined, destroyed, Calls, Hist, pcP, pcC>>

\* catch (...)：记录异常、置取消、清队、通知（L95～102）。busy_ 保持原值。
WCatchBody ==
  /\ pcW = "W_CatchBody" /\ lock = "W"
  /\ error' = curFault
  /\ cancelled' = TRUE
  /\ discarded' = discarded \union Elems(queue)
  /\ queue' = <<>>
  /\ startedAtCancel' = Len(started)
  /\ WakeAll
  /\ lock' = NoHolder
  /\ pcW' = "W_Done" /\ workerExited' = TRUE
  /\ UNCHANGED <<submitted, active, started, completed, failed, closed, busy, joined, destroyed, curFault, finishCbRuns,
                 idleReturns, checkReturns, Calls, pcP, pcC>>
  /\ NoHit

WorkerStep == WClearBusy \/ WPred \/ WCheck \/ WPop \/ WSetBusy \/ WCatchBody

(***************************************************************************)
(* 控制者 C：cancel()（L61～67）与析构（L13～16）                               *)
(***************************************************************************)
Cancel ==
  /\ pcC = "Idle" /\ CancelEnabled /\ ~destroyed /\ lock = NoHolder
  /\ cancelled' = TRUE
  /\ discarded' = discarded \union Elems(queue)
  /\ queue' = <<>>
  /\ startedAtCancel' = Len(started)
  /\ CancelNotify
  /\ pcC' = "CancelDone"
  /\ hit' = IF pcP = "S_Wait" THEN "CancelWhileBlocked"
            ELSE IF pcW = "W_Wait" /\ Len(queue) = 0 THEN "CancelWhileIdleSleep"
            ELSE IF pcW = "W_FinishCb" THEN "CancelAfterQualify"
            ELSE "none"
  /\ UNCHANGED <<lock, submitted, active, started, completed, failed, closed, error, busy, workerExited, joined,
                 curFault, finishCbRuns, destroyed, idleReturns, checkReturns, Calls, pcP, pcW>>

\* ~VaePipeline：cancel() 后 join。
CtrlDestroy ==
  /\ pcC \in {"Idle", "CancelDone"} /\ pcP = "Done" /\ lock = NoHolder
  /\ cancelled' = TRUE
  /\ discarded' = discarded \union Elems(queue)
  /\ queue' = <<>>
  /\ startedAtCancel' = Len(started)
  /\ CancelNotify
  /\ pcC' = "Destroying"
  /\ UNCHANGED <<lock, submitted, active, started, completed, failed, closed, error, busy, workerExited, joined,
                 curFault, finishCbRuns, destroyed, idleReturns, checkReturns, Calls, pcP, pcW>>
  /\ NoHit

CtrlJoinReturn ==
  /\ pcC = "Destroying" /\ workerExited
  /\ joined' = TRUE /\ destroyed' = TRUE /\ pcC' = "Done"
  /\ UNCHANGED <<Sync, Own, closed, cancelled, error, busy, workerExited, curFault, finishCbRuns, Calls, Hist, pcP, pcW>>
  /\ NoHit

\* 终态自循环：仅已处理结果且完成回收的状态允许停留。
Terminal == destroyed /\ pcP = "Done" /\ pcW = "W_Done" /\ pcC = "Done" /\ UNCHANGED vars

(***************************************************************************)
(* 规格                                                                        *)
(***************************************************************************)
Init ==
  /\ lock = NoHolder
  /\ w = [t \in Threads |-> "none"]
  /\ pcP = "Idle" /\ pcW = "W_Lock" /\ pcC = "Idle"
  /\ submitted = <<>> /\ queue = <<>> /\ active = NoTask
  /\ started = <<>> /\ completed = <<>> /\ discarded = {} /\ failed = {}
  /\ closed = FALSE /\ cancelled = FALSE /\ error = "none" /\ busy = FALSE
  /\ workerExited = FALSE /\ joined = FALSE /\ destroyed = FALSE /\ curFault = "none" /\ finishCbRuns = 0
  /\ waitIdleCalls = 0 /\ checkCalls = 0 /\ finishCalls = 0 /\ aborted = FALSE
  /\ startedAtCancel = 0 /\ idleReturns = {} /\ checkReturns = {}
  /\ hit = "none"

Next == ProducerChoice \/ PAcquire \/ SubmitPred \/ WakeP \/ SpuriousP \/ SubmitBody
         \/ WaitIdlePred \/ WaitIdleBody \/ CheckBody \/ FinishClose \/ JoinReturn \/ FinishCheck
         \/ WAcquire \/ WorkerStep \/ WWake \/ WSpurious \/ ConsumeOk \/ ConsumeThrow
         \/ WFinishOk \/ WFinishThrow
         \/ Cancel \/ CtrlDestroy \/ CtrlJoinReturn \/ Terminal

(***************************************************************************)
(* 公平性（docs/assumptions.md）：线程步骤弱公平；锁竞争无永久饥饿用强公平；       *)
(* 回调最终返回或抛错；驱动者最终关闭；析构最终回收。Cancel 为环境事件，无公平性。 *)
(***************************************************************************)
FairProducer ==
  /\ SF_vars(PAcquire \/ WakeP \/ FinishCheck)
  /\ WF_vars(ProducerStep)
  /\ WF_vars(ProducerChoice)
FairWorker ==
  /\ SF_vars(WAcquire \/ WWake)
  /\ WF_vars(WorkerStep)
  /\ WF_vars(ConsumeOk \/ ConsumeThrow)
  /\ WF_vars(WFinishOk \/ WFinishThrow)
FairController == WF_vars(CtrlDestroy \/ CtrlJoinReturn)

Spec == Init /\ [][Next]_vars /\ FairProducer /\ FairWorker /\ FairController

(***************************************************************************)
(* 判定：类型、不变式（V01～V13）、可达性、活性（VL01～VL07）                     *)
(***************************************************************************)
TypeOK ==
  /\ lock \in Threads \union {NoHolder}
  /\ w \in [Threads -> {"none", "waiting", "woken"}]
  /\ pcP \in {"Idle", "S_Lock", "S_Pred", "S_Wait", "S_Body", "WI_Lock", "WI_Pred", "WI_Wait", "WI_Body",
              "C_Lock", "C_Hold", "F_Lock", "F_Hold", "F_Join", "F_Check", "Done"}
  /\ pcW \in {"W_Lock", "W_Loop", "W_Pred", "W_Wait", "W_Check", "W_Pop", "W_SetBusy", "W_Consume",
              "W_FinishCb", "W_CatchLock", "W_CatchBody", "W_Done"}
  /\ pcC \in {"Idle", "CancelDone", "Destroying", "Done"}
  /\ IsSeqOf(submitted, Tasks) /\ IsSeqOf(queue, Tasks)
  /\ IsSeqOf(started, Tasks) /\ IsSeqOf(completed, Tasks)
  /\ active \in Tasks \union {NoTask}
  /\ discarded \subseteq Tasks /\ failed \subseteq Tasks
  /\ error \in Errors \union {"none"} /\ curFault \in Errors \union {"none"}
  /\ idleReturns \subseteq [result : Results, queueEmpty : BOOLEAN, busy : BOOLEAN, inFlight : BOOLEAN]
  /\ checkReturns \subseteq [site : Sites, result : Results, error : Errors \union {"none"},
                             cancelled : BOOLEAN, closed : BOOLEAN]
  /\ hit \in ReachGoals \union {"none"}

V01 == Len(queue) <= Capacity
V02 == /\ StrictlySorted(queue) /\ StrictlySorted(started) /\ StrictlySorted(completed)
         /\ Elems(completed) \subseteq Elems(started) /\ failed \subseteq Elems(started)
         /\ (Len(queue) = 0 \/ Len(started) = 0 \/ Head(queue) > started[Len(started)])
V03 == NoDup(started) /\ NoDup(completed)
V04 == \A t \in Elems(submitted) :
         (IF t \in Elems(queue) THEN 1 ELSE 0) + (IF t = active THEN 1 ELSE 0)
       + (IF t \in Elems(completed) THEN 1 ELSE 0) + (IF t \in discarded THEN 1 ELSE 0)
       + (IF t \in failed THEN 1 ELSE 0) = 1
V05 == \A r \in checkReturns : r.site = "submit" /\ r.result = "ok" => ~r.closed
V06 == cancelled => Len(started) = startedAtCancel
V07 == \A r \in idleReturns : r.result = "ok" => r.queueEmpty /\ ~r.busy /\ ~r.inFlight
V08 == finishCbRuns <= 1
V09 == finishCbRuns >= 1 => completed = submitted /\ Len(queue) = 0
V10 == \A r \in checkReturns : r.error # "none" => r.result = r.error
V11 == destroyed => joined /\ workerExited
V12 == \A t \in Elems(queue) \union (IF active = NoTask THEN {} ELSE {active}) : t \in Elems(submitted)
V13 == \A r \in checkReturns : (r.error # "none" \/ r.cancelled) => r.result # "ok"

Reach_BlockedSubmit      == hit # "BlockedSubmit"
Reach_BackpressureWoken  == hit # "BackpressureWoken"
Reach_SpuriousWake       == hit # "SpuriousWake"
Reach_EmptyQueueSleep    == hit # "EmptyQueueSleep"
Reach_CancelWhileBlocked == hit # "CancelWhileBlocked"
Reach_CancelWhileIdleSleep == hit # "CancelWhileIdleSleep"
Reach_CancelAfterQualify == hit # "CancelAfterQualify"
Reach_ConsumeFault       == hit # "ConsumeFault"
Reach_FinishFault        == hit # "FinishFault"
Reach_FinishOk           == hit # "FinishOk"
Reach_FinishTwice        == hit # "FinishTwice"
Reach_SubmitAfterClose   == hit # "SubmitAfterClose"
Reach_WaitIdleOk         == hit # "WaitIdleOk"
Reach_WaitIdleCancel     == hit # "WaitIdleCancel"
Reach_WaitIdleError      == hit # "WaitIdleError"
Reach_ErrorObserved      == hit # "ErrorObserved"
Reach_CancelObserved     == hit # "CancelObserved"
Reach_Drained            == hit # "Drained"

VL01 == pcP = "S_Wait" ~> pcP = "Idle"
VL02 == \A t \in Tasks : (t \in Elems(submitted) ~> (t \in Elems(completed) \/ t \in discarded \/ t \in failed))
VL03 == pcP = "F_Lock" ~> pcP = "Idle"
VL04 == cancelled ~> workerExited
VL05 == (error # "none" /\ pcP \in {"S_Wait", "WI_Wait", "F_Join"}) ~> pcP = "Idle"
VL06 == pcP = "WI_Wait" ~> pcP = "Idle"
VL07 == ((pcP = "F_Join" \/ pcC = "Destroying") /\ workerExited) ~> joined

=============================================================================
=====