# 输入单轮 tts-bin 日志。计时使用毫秒，output_s 使用秒。
/^\[perf\] 耗时明细/ {
    for (i = 1; i < NF; i++) {
        if ($i == "prefill") pre = $(i+1)
        if ($i == "decoder(AR+VAE)") dec = $(i+1)
    }
}
/^\[audio\]/ {
    for (i = 1; i <= NF; i++) {
        if ($i ~ /^output_s=/) seconds = substr($i, 10)
    }
}
END {
    if (pre !~ /^[0-9.]+$/ || dec !~ /^[0-9.]+$/ || seconds + 0 <= 0) {
        print "缺少串行 prefill、decoder 或输出时长，请检查日志" > "/dev/stderr"
        exit 1
    }
    printf "prefill=%gms decode=%gms total=%gms output=%.6fs RTF=%.6f\n", \
        pre, dec, pre + dec, seconds, (pre + dec) / (1000 * seconds)
}
