#!/usr/bin/env python3
"""Text-to-speech and dictation with the 3B model and Apple's speech adapters (macOS only).

  afm_speech.py voices
  afm_speech.py say "Hello there." -m afm-v11.2-ifp.gguf --lora voice.lora.gguf --voice nora -o hello.wav
  afm_speech.py transcribe hello.wav -m afm-v11.2-ifp.gguf --lora asr_natural_dictation_speech.lora.gguf

Run build.sh once first. Everything Apple made is read from the files installed on this Mac."""
import argparse, array, glob, os, plistlib, re, subprocess, sys, tempfile, wave

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../afm2gguf')
import afm2gguf as A
import numpy as np

SPEC_ENC, SPEC_DEC = 'com.apple.fm.speech.tokenizer_v1.generic_sparse', 'com.apple.fm.speech.detokenizer_v1.generic'

def asset(spec):
    a = A.find_asset(spec)
    if a is None or not os.path.isdir(f'{a}/.AssetData'): sys.exit(f'error: {spec} is not installed on this Mac')
    return f'{a}/.AssetData'

def voices():
    """(voice, locale) pairs, US English first"""
    v = []
    for f in glob.glob(f'{asset(SPEC_DEC)}/VoiceEmbeddingMapping_*.plist'):
        loc = re.search(r'Mapping_(.+)\.plist', f)[1]
        v += [(k, loc) for k in plistlib.load(open(f, 'rb'))]
    return sorted(v, key=lambda x: (x[1] != 'en-US', x[1], x[0]))

def tool(name, *args, **kw):
    exe = f'{HERE}/build/afm-{name}'
    if not os.path.exists(exe): sys.exit('error: run speech/build.sh <llama.cpp dir> first')
    r = subprocess.run([exe, *map(str, args)], **kw)
    if r.returncode: sys.exit(f'error: afm-{name} failed ({r.returncode})')

def audio_table():
    """model file and the offsets of the codes and scales of the 64,000 audio rows. The codes end where the text embedding's begin;
    the scales end a little before the text scales, with padding, so they are located by how they track the size of the rows."""
    odix = f'{A.package(asset(A.SPEC_MODEL))}/main-h16g.odix'
    with np.errstate(invalid='ignore'): A.embedding(odix)
    text, scales = A.embedding.at; n = 64000; codes = text - n*A.D//2
    d = np.memmap(odix, np.uint8, 'r'); b = np.asarray(d[codes:text]).reshape(n//8, A.D, 4)
    q = np.stack([b >> (4*k) & 15 for k in (0, 1)], -1).reshape(n//8, A.D, 8).astype(np.float32); q[q > 7] -= 16
    size = np.log(np.sqrt((q**2).sum(1)).ravel() + 1e-6); size -= size.mean(); fit = []
    for pad in range(0, 4096, 2):
        o = scales - 2*n - pad; s = np.frombuffer(d[o:o+2*n].tobytes(), '<f2').astype(np.float32)
        if not np.isfinite(s).all() or s.min() <= 0: continue
        s = np.log(s); fit.append((float((s - s.mean()) @ size)/(n*s.std()*size.std()), o))
    fit.sort()                                                            # a row with larger codes has a smaller scale
    if len(fit) < 2 or fit[0][0] > -0.2 or fit[0][0] > 1.5*fit[1][0]: sys.exit('error: audio table not found in this version of the model')
    return odix, codes, fit[0][1]

def say(a):
    known = voices(); loc = a.locale or next((l for v, l in known if v == a.voice), None)
    if (a.voice, loc) not in known: sys.exit(f'error: no voice {a.voice}; see `afm_speech.py voices`')
    if not a.text.strip(): sys.exit('error: no text')
    with tempfile.TemporaryDirectory() as t:
        tool('tts', a.model, a.lora, *audio_table(), loc, a.voice, f'{t}/tok', a.max_tokens, a.temp, a.seed, input=a.text.strip().encode())
        tool('detok', asset(SPEC_DEC), loc, a.voice, f'{t}/tok', f'{t}/f32')
        f = array.array('f', open(f'{t}/f32', 'rb').read())
    with wave.open(a.out, 'wb') as w:
        w.setparams((1, 2, 24000, 0, 'NONE', ''))
        w.writeframes(array.array('h', [int(max(-1, min(1, x))*32767) for x in f]).tobytes())
    print(f'wrote {a.out} ({len(f)/24000:.1f} s)')

def transcribe(a):
    enc = f'{asset(SPEC_ENC)}/tokenizer.mlmodelc/model.specialization.bundle/model.bnnsir'
    with tempfile.TemporaryDirectory() as t:
        if subprocess.run(['afconvert', '-f', 'WAVE', '-d', 'LEI16@16000', '-c', '1', a.sound, f'{t}/s.wav']).returncode:
            sys.exit(f'error: cannot read {a.sound}')
        tool('asr', a.model, a.lora, enc, f'{t}/s.wav')

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest='cmd', required=True)
    s.add_parser('voices', help='list the voices on this Mac')
    y = s.add_parser('say', help='text to speech'); y.add_argument('text')
    y.add_argument('--voice', default='nora'); y.add_argument('--locale', help="default: the voice's own")
    y.add_argument('-o', '--out', default='speech.wav'); y.add_argument('--max-tokens', type=int, default=3000, help='12.5 per second of sound')
    y.add_argument('--temp', type=float, default=0, help='0 (default) always picks the most likely token'); y.add_argument('--seed', type=int, default=1)
    r = s.add_parser('transcribe', help='speech to text'); r.add_argument('sound', help='any sound file macOS can read')
    for q in (y, r):
        q.add_argument('-m', '--model', required=True, help='3B GGUF'); q.add_argument('--lora', required=True, help='speech adapter GGUF')
    a = p.parse_args()
    if a.cmd == 'voices':
        for v, l in voices(): print(f'{l}  {v}')
    else: (say if a.cmd == 'say' else transcribe)(a)

if __name__ == '__main__': main()
