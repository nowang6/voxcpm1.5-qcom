import sys

import numpy as np

infile=sys.argv[1]
outfile=sys.argv[2]

fout = open(outfile, "w")
fout.write('\t'.join(["utt", "wav_res", "res_wer", "text_ref", "text_res",
                  "res_wer_ins", "res_wer_del", "res_wer_sub"]) + '\n')
wers = []
wers_below50 = []
wers_clip = []
n_higher_than_50 = 0
for line in open(infile).readlines():
    wav_path, wer, text_ref, text_res, inse, dele, subs = line.strip().split("\t")
    if float(wer) > 0.5:
        n_higher_than_50 += 1
    else:
        wers_below50.append(float(wer))

    wers.append(float(wer))
    wers_clip.append(min(float(wer), 1.0))
    fout.write(line)

wer = round(np.mean(wers)*100,3)
wer_below50 = round(np.mean(wers_below50)*100,3)
wer_clip = round(np.mean(wers_clip)*100,3)

fout.write(f"WER: {wer}, WER_L50: {wer_below50}, WER_CLIP: {wer_clip}\n")
fout.close()

print(f"WER: {wer}%\n")
print(n_higher_than_50)
