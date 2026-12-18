#!/usr/bin/env bash
# 可独立重算已取回的 QCS8550 日志。异常轮次单列，保留正常轮次的汇总。
set -euo pipefail
dir=${1:?请提供结果目录}
rounds=${2:-6}
[[ $rounds =~ ^[1-9][0-9]*$ ]] || exit 2
rtf_awk=$(dirname "$0")/rtf.awk
: > "$dir/rejected.txt"
: > "$dir/wav.sha256"

extract_run() {
    local arm=$1 len=$2 run=$3 file="$dir/$1-$2/$3" rtf dit
    [[ -s $file.log ]] || { echo "日志缺失或为空" >&2; return 1; }
    [[ -s $file.wav ]] || { echo "音频缺失或为空" >&2; return 1; }
    rtf=$(awk -f "$rtf_awk" "$file.log") || return 1
    dit=$(awk -v arm="$arm" '
        /^RUN_FAILED/ { bad=1 }
        /\[dit per-frame\]/ {
            for (i=1; i<=NF; i++) {
                split($i, kv, "=")
                if (kv[2] ~ /^[0-9]+([.][0-9]+)?$/) d[kv[1]]=kv[2]
            }
        }
        /^\[dit-split\] mode=/ {
            config=($2=="mode=" arm && $3=="pin_requested=" (arm=="off"?0:1) && $4=="shapes=4")
        }
        /^\[dit-split\] k=/ {
            if (seen[$2,$3]++) bad=1
            shapes++
            if (arm=="auto" ? !/ nth=3 加权 bounds=[0-9,]+ .* cpu=5,6,7$/ : !index($0,"均分（模式 " arm "）")) {
                print $0 > "/dev/stderr"
                bad=1
            }
        }
        END {
            if (!config || shapes!=4 || bad) {
                print "运行失败、行分配回退或报告不完整" > "/dev/stderr"
                exit 1
            }
            if (d["n"]+0<=0 || !("p50" in d && "mean" in d && "max" in d)) {
                print "缺少 DiT 每帧统计" > "/dev/stderr"
                exit 1
            }
            print d["n"],d["p50"],d["mean"],d["max"]
        }' "$file.log") || return 1
    # rtf.awk 输出五个带单位的字段。统一转换为毫秒、秒和无量纲比值。
    awk -v row="$arm $len $run" -v dit="$dit" '{
        for (i=1; i<=5; i++) sub(/^[^=]*=/,"",$i)
        sub(/ms$/,"",$1); sub(/ms$/,"",$2); sub(/ms$/,"",$3); sub(/s$/,"",$4)
        print row,$1,$2,$3,$4,$5,dit
    }' <<< "$rtf"
}

for arm in off even auto; do
    for len in short long; do
        for ((r=1; r<=rounds; r++)); do
            wav="$arm-$len/run$r.wav"
            if [[ -s $dir/$wav ]]; then (cd "$dir" && sha256sum "$wav") >> "$dir/wav.sha256"; fi
            if ! reason=$(extract_run "$arm" "$len" "run$r" 2>&1); then
                printf '%s %s run%d %s\n' "$arm" "$len" "$r" "$reason" >> "$dir/rejected.txt"
                continue
            fi
            echo "$reason"
        done
    done
done > "$dir/runs.txt"
# 每组、每句：代表轮（按 RTF 排序第 (c+1)/2 轮，字段同属一轮）与常规中位数（各列第 c/2、c/2+1 个值的平均）。
awk '
    { key = $1 " " $2; n[key]++; run[key, n[key]] = $0 }
    function val(key, i, col,    f) { split(run[key, i], f, " "); return f[col] }
    function median(key, col, c,    i, j, t, v) {
        for (i = 1; i <= c; i++) m[i] = val(key, i, col) + 0
        for (i = 1; i <= c; i++) for (j = i + 1; j <= c; j++) if (m[j] < m[i]) { t = m[i]; m[i] = m[j]; m[j] = t }
        return c % 2 ? m[(c + 1) / 2] : (m[c / 2] + m[c / 2 + 1]) / 2
    }
    END {
        printf "%-4s %-5s %-9s %4s  %9s %9s %9s %11s %9s  %s\n", "组别", "句长", "口径", "轮数", "prefill(ms)", "decode(ms)", "合计(ms)", "变速后(s)", "RTF", "DiT ms/帧 p50 mean max（帧数）"
        split("off even auto", arms, " "); split("short long", lens, " ")
        for (a = 1; a <= 3; a++) for (l = 1; l <= 2; l++) {
            key = arms[a] " " lens[l]; c = n[key]
            if (!c) { print key, "无有效轮次"; continue }
            for (i = 1; i <= c; i++) r[i] = val(key, i, 8) + 0
            for (i = 1; i <= c; i++) for (j = i + 1; j <= c; j++) if (r[j] < r[i]) { t = r[i]; r[i] = r[j]; r[j] = t; t = run[key, i]; run[key, i] = run[key, j]; run[key, j] = t }
            split(run[key, int((c + 1) / 2)], f, " ")
            printf "%-4s %-5s %-9s %4d  %9s %9s %9s %11s %9.6f  %s %s %s（%s）\n", f[1], f[2], "代表轮" f[3], c, f[4], f[5], f[6], f[7], f[8], f[10], f[11], f[12], f[9]
            printf "%-4s %-5s %-9s %4d  %9.1f %9.1f %9.1f %11.3f %9.6f  %s %.2f %s（%s）\n", f[1], f[2], "中位数", c, median(key, 4, c), median(key, 5, c), median(key, 6, c), median(key, 7, c), median(key, 8, c), median(key, 10, c), median(key, 11, c), median(key, 12, c), median(key, 9, c)
        }
    }' "$dir/runs.txt" | tee "$dir/summary.txt"
echo "WAV SHA256（同句各组、各轮应一致）："
awk '{ len = $2; sub(/\/.*$/, "", len); sub(/^[a-z]+-/, "", len); c[len " " $1]++ }
     END { for (k in c) printf "  %s ×%d\n", k, c[k] }' "$dir/wav.sha256" | sort
echo "结果：$dir/"
if [[ -s $dir/rejected.txt ]]; then
    echo "以下轮次未计入汇总" | tee -a "$dir/summary.txt" >&2
    tee -a "$dir/summary.txt" < "$dir/rejected.txt" >&2
    exit 1
fi
