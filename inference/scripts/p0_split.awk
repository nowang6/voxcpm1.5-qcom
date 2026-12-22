# P-smoke 的六种九列矩阵。只接受有完整测量窗和实际绑核记录的加权结果。
BEGIN {
    split("1024x1024 1024x128 1024x4096 4096x1024 32x1024 128x256", expected)
    for (i in expected) needed[expected[i]] = 1
}
/^\[dit-split\]/ { print }
/^\[dit-split\] mode=/ {
    if ($0 != "[dit-split] mode=auto pin_requested=1 shapes=6" || header++) bad = 1
}
/^\[dit-split\] k=/ {
    key = substr($2, 3) "x" substr($3, 3)
    if (!header || !needed[key] || $4 != "nth=3" || $5 != "加权") bad = 1
    delete needed[key]
    if ($6 !~ /^bounds=0,[0-9]+,[0-9]+,[0-9]+$/ || split(substr($6, 8), b, ",") != 4 ||
        !(0 < b[2]+0 && b[2]+0 < b[3]+0 && b[3]+0 < b[4]+0 && b[4]+0 == substr($3, 3)+0)) bad = 1
    if ($NF !~ /^cpu=[567],[567],[567]$/ || split(substr($NF, 5), cpu, ",") != 3 ||
        cpu[1] == cpu[2] || cpu[1] == cpu[3] || cpu[2] == cpu[3]) bad = 1
}
END {
    for (key in needed) bad = 1
    exit (bad || header != 1)
}
