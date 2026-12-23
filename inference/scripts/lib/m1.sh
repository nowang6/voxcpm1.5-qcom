#!/usr/bin/env bash
# shellcheck disable=SC2154
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../profile.sh"
m1_profile() {
    case "$2" in R0|AB|P1D) ;; *) echo "M1 不支持 $2" >&2; return 2;; esac
    load_profile "$2" || return 2
    case "$1" in
        qcs8550) ;;
        sm6650) export VOXCPM_DIT_ROW_SPLIT=off ;;
        *) return 2 ;;
    esac
    [[ $spec_model == voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf ]]
}
m1_digest() {
    echo "ba2be68cf4c3db760de8796b68d6764decf6b097517a55d680bdedd470ddbab9  $model" | sha256sum -c -
}

m1_check_pairs() {
    local folder=$1 reference=$2 lang uid key frames stop
    awk -F '\t' 'NF!=6 || $3!=42 || seen[$1,$2]++{exit 1}
        {counts[$1]++}
        END{if(NR!=16 || counts["zh"]!=4 || counts["en"]!=4 || counts["hard_zh"]!=4 || counts["hard_en"]!=4)exit 1}' tests/m1-pairs.tsv
    printf 'sample\tpatches\tstop\tsha256\n' >"$folder/pairs.tsv"
    while IFS=$'\t' read -r lang uid _; do
        key=$lang-$uid
        sed -n 's/^\[tts\] 帧数=\([0-9]*\) stop=\([01]\).*/\1 \2/p' "$folder/$key.log" >"$folder/$key.stop"
        read -r frames stop <"$folder/$key.stop"
        [[ $frames =~ ^[1-9][0-9]*$ && $(wc -l <"$folder/$key.stop") == 1 ]]
        [[ $(stat -c %s "$folder/$key.wav") == $((44+frames*7056*2)) ]]
        awk -F, -v n="$frames" 'NR>1 && ($1!=NR-2 || $2!~/^[0-9]+$/){exit 1}
          END{if(NR!=n+1)exit 1}' "$folder/$key.csv.frames.csv"
        awk -F, -v n="$frames" 'NR==1{next}
          $1!=NR-2 || $2<1 || $2>3 || $3!=$2*7056 || $4!=$3{exit 1}
          {k+=$2} END{if(k!=n)exit 1}' "$folder/$key.csv"
        cut -d, -f1,2 "$folder/$key.csv.frames.csv" >"$folder/$key.hash"
        cmp "$folder/$key.stop" "$reference/$key.stop"
        cmp "$folder/$key.hash" "$reference/$key.hash"
        cmp "$folder/$key.wav" "$reference/$key.wav"
        printf '%s\t%s\t%s\t%s\n' "$key" "$frames" "$stop" "$(sha256sum "$folder/$key.wav" | cut -d' ' -f1)" >>"$folder/pairs.tsv"
        if [[ $stop == 0 ]]; then echo "$key 超限，须单列核查" >&2; fi
    done <tests/m1-pairs.tsv
}

m1_check_even() {
    awk -v shapes="$dit_shapes" '
      BEGIN{n=split(shapes,a);for(i in a)need[a[i]]=1}
      /^\[dit-split\] mode=/ {if ($0!="[dit-split] mode=off pin_requested=1 shapes=" n || header++) bad=1}
      /^\[dit-split\] k=/ {
        key=substr($2,3) "x" substr($3,3)
        if(!header || !need[key] || $0!~/ 均分（模式 off）$/) bad=1
        delete need[key]
      }
      END{for(i in need)bad=1; exit(bad || header!=1)}' "$1"
}

m1_check_pressure() {
    local folder=$1 samples
    samples=$(sed -n 's/^PASS: sink writes=4 samples=\([0-9]*\) .*/\1/p' "$folder/slow.log")
    [[ $samples =~ ^[1-9][0-9]*$ ]]
    awk -F, -v samples="$samples" '
      NR==1 { next }
      {
        n = NR<=3 ? 3 : (NR==4 ? 1 : 0)
        if ($1!=NR-2 || $2!=n || $3!=n*7056 || !($4>0)) bad=1
        count+=$4
        if (NR==4 && $7<$11 && $7-$6>100) waited=1
      }
      END {exit (bad || NR!=5 || count!=samples || !waited)}' "$folder/slow.csv"
}

# 与 PCM 回调哈希交叉核对，防止进程提早退出或吞掉恢复请求。
m1_check_stress() {
    local folder=$1 log
    for log in repeat hour; do
        awk -v test="$log" '
        /^\[repeat\] index=/ {
            if ($2!="index=" requests+0 || $3!~/^hash=[0-9]+$/) bad=1
            slot=(test=="hour" ? requests%2 : 0)
            if (slot in hashes && hashes[slot]!=$3) bad=1
            hashes[slot]=$3
            requests++
        }
        /^\[repeat\] fd=/ {
            if(test=="repeat" && $4!="samples=49392")bad=1
            fds++
        }
        /^\[repeat\] Threads:/ {threads++}
        /^\[repeat\] VmRSS:/ {rss++}
        /^\[buffers\]/ {if ($2!="history=5" || $5!="wav=0") bad=1; buffers++}
        /^\[pipeline\] queue_capacity=/ {if($2!="queue_capacity=1" || $3!="queue_peak=1" || $5!="queue_bytes_peak=4608")bad=1; queues++}
        /^PASS: sink writes=/ {pass++}
        END {
            if (test=="repeat" ? requests!=30 : requests<4 || hashes[0]==hashes[1]) bad=1
            exit (bad || pass!=1 || requests!=fds || requests!=threads || requests!=rss || requests!=buffers || requests!=queues)
        }' "$folder/$log.log"
    done
    test "$(grep -c '^\[tts\] PCM 消费者取消' "$folder/repeat.log")" -eq 2
    test "$(grep -c '^\[tts\] injected sink' "$folder/repeat.log")" -eq 2
}
