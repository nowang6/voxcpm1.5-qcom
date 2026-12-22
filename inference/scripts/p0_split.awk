# 全 F16 DiT 使用四种形状，P-smoke 再加两种 Q8 形状。按预设校验，禁止按日志降级。
BEGIN {
    if (profile == "") { print "请指定 -v profile=deploy 或实际 P-smoke 组名（如 P1A）" > "/dev/stderr"; bad=1; exit 2 }
    shapes = "1024x1024 1024x128 1024x4096 4096x1024"
    if (profile != "deploy") shapes = shapes " 32x1024 128x256"
    n = split(shapes, expected)
    for (i in expected) needed[expected[i]] = 1
}
/^\[dit-split\]/ { print }
/^\[dit-split\] mode=/ {
    if ($0 != ("[dit-split] mode=auto pin_requested=1 shapes=" n) || header++) bad = 1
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
