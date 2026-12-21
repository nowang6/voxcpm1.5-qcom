---------------------------- MODULE Common ----------------------------
(***************************************************************************)
(* 公共纯函数：序列与集合上的判定辅助。不含 CONSTANT / VARIABLE，被各规格 EXTENDS。*)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

NoDup(s) == \A i, j \in 1..Len(s) : s[i] = s[j] => i = j
StrictlySorted(s) == \A i \in 1..(Len(s) - 1) : s[i] < s[i + 1]
Elems(s) == {s[i] : i \in 1..Len(s)}
IsSeqOf(s, S) == \A i \in 1..Len(s) : s[i] \in S
IsPrefix(p, s) == Len(p) <= Len(s) /\ SubSeq(s, 1, Len(p)) = p
IsSuffix(suf, s) == Len(suf) <= Len(s) /\ SubSeq(s, Len(s) - Len(suf) + 1, Len(suf)) = suf

RECURSIVE Flatten(_)
Flatten(ss) == IF Len(ss) = 0 THEN <<>> ELSE Head(ss) \o Flatten(Tail(ss))

(* 序列中满足谓词的位置集合（谓词以布尔序列表示）。*)
PositionsOf(b) == {i \in 1..Len(b) : b[i]}
=============================================================================
=====