"""Run a list of configs x seeds over the 3 GPUs (PER_GPU concurrent jobs each). Skips finished runs.

python hakka/exp261221/run_stage.py A            # stage presets below
python hakka/exp261221/run_stage.py custom '<json list of configs>'
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib as L  # noqa: E402

SEEDS = [0, 1, 2]
GPUS = os.environ.get('RUN_GPUS', '0,1,2').split(',')
PER_GPU = 3

ARCH = {'A1': 'conv', 'A2': 'time', 'A3': 'pitch', 'A4': 'axial'}
PRESET = {
    'A': [dict(name='A0', arch='none', seeds=[0])] +
         [dict(name=f'{a}-{m}', arch=arch, mode=m, layers=2, losses='dtw') for a, arch in ARCH.items() for m in ('N', 'NO')],
}


def cmd(c, seed, gpu):
    a = ['python', os.path.join(HERE, 'train.py'), '--name', c['name'], '--arch', c['arch'], '--seed', str(seed), '--gpu', gpu]
    for k in ('mode', 'layers', 'losses', 'lam'):
        if k in c:
            a += [f'--{k}', str(c[k])]
    if c.get('no_aug'):
        a.append('--no-aug')
    return a


def run(configs):
    jobs = [(c, s) for c in configs for s in c.get('seeds', SEEDS)
            if not os.path.isfile(os.path.join(L.OUT, 'runs', c['name'], f'seed{s}', 'result.json'))]
    os.makedirs(os.path.join(L.OUT, 'logs'), exist_ok=True)
    slots = {g: [] for g in GPUS}
    print(f'{len(jobs)} jobs', flush=True)
    while jobs or any(slots.values()):
        for g in GPUS:
            slots[g] = [p for p in slots[g] if p.poll() is None]
            while jobs and len(slots[g]) < PER_GPU:
                c, s = jobs.pop(0)
                log = open(os.path.join(L.OUT, 'logs', f"{c['name']}_seed{s}.log"), 'w')
                slots[g].append(subprocess.Popen(cmd(c, s, g), stdout=log, stderr=subprocess.STDOUT,
                                                 env={**os.environ, 'OMP_NUM_THREADS': '2'}))
                print(time.strftime('%H:%M:%S'), 'start', c['name'], s, 'gpu', g, flush=True)
        time.sleep(10)
    print('stage done', flush=True)


if __name__ == '__main__':
    st = sys.argv[1]
    run(PRESET[st] if st in PRESET else json.loads(sys.argv[2]))
