import signal
LIMIT_HOURS = 10.5
# everything needed is on this machine now, so the runs do not use the internet
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
# --- repair run_model.py for a 15 GB GPU: memory-saving training, and safe handling of an out-of-memory example
def repair(path='run_model.py'):
    s = open(path).read()
    if 'WEBWM-REPAIRED' in s:
        return 'run_model.py was already repaired'
    edits = [
        ('    device = "cuda" if torch.cuda.is_available() else "cpu"\n',
         '    device = "cuda" if torch.cuda.is_available() else "cpu"\n'
         '    # WEBWM-REPAIRED: on a GPU under 20 GB, train with gradient checkpointing (same gradients, far less memory)\n'
         '    if a.mode == "train" and device == "cuda" and torch.cuda.get_device_properties(0).total_memory < 20e9:\n'
         '        a.grad_ckpt = True\n'),
        ('        opt.zero_grad()\n        for b in range(0, len(data), a.bs):\n',
         '        opt.zero_grad()\n        got, oom = 0, False\n        for b in range(0, len(data), a.bs):\n'),
        ('                seen_tokens += int(att.sum())\n            except OOM:\n',
         '                seen_tokens += int(att.sum())\n                got += 1\n            except OOM:\n'),
        ('                oom_skipped += len(batch)\n'
         '                del inp, lab, att\n'
         '                torch.cuda.empty_cache()\n'
         '                print(f"  out of GPU memory on a {width}-token example; skipped ({oom_skipped} so far)", flush=True)\n',
         '                oom = True\n'
         '            if oom:                               # clean up outside the handler, so the memory is really released\n'
         '                oom, got, loss = False, 0, None\n'
         '                oom_skipped += len(batch)\n'
         '                opt.zero_grad(set_to_none=True)   # drop the partial gradients of this step\n'
         '                import gc\n'
         '                gc.collect()\n'
         '                torch.cuda.empty_cache()\n'
         '                print(f"  out of GPU memory on a {width}-token example; skipped ({oom_skipped} so far)", flush=True)\n'),
        ('                scaler.unscale_(opt)\n'
         '                torch.nn.utils.clip_grad_norm_(params, 1.0)\n'
         '                scaler.step(opt)\n'
         '                scaler.update()\n'
         '                opt.zero_grad()\n',
         '                if got:                           # nothing to apply if every example of this step was skipped\n'
         '                    scaler.unscale_(opt)\n'
         '                    torch.nn.utils.clip_grad_norm_(params, 1.0)\n'
         '                    scaler.step(opt)\n'
         '                    scaler.update()\n'
         '                opt.zero_grad()\n'
         '                got = 0\n'),
    ]
    for old, new in edits:
        if s.count(old) != 1:
            raise RuntimeError('run_model.py does not look as expected, so it was not changed. Send this message to Claude: ' + repr(old[:60]))
        s = s.replace(old, new)
    open(path, 'w').write(s)
    return 'run_model.py repaired for a small GPU'
# stop anything left over from an earlier attempt in this session, so the GPUs start empty
def leftover():
    found = []
    for pid in (p for p in os.listdir('/proc') if p.isdigit()):
        try:
            argv = open(f'/proc/{pid}/cmdline', 'rb').read().decode('utf-8', 'replace').split('\0')
        except Exception:
            continue
        if int(pid) != os.getpid() and (any(x in ('run_model.py', 'run_authors_model.py') for x in argv)
                                        or any(x.startswith('import sys, run_all') for x in argv)):
            found.append((int(pid), any(x.startswith('import sys, run_all') for x in argv)))
    return found
for drivers_first in (True, False):
    for pid, is_driver in leftover():
        if is_driver == drivers_first:
            try:
                os.kill(pid, signal.SIGKILL)
                print('stopped a leftover process from the earlier attempt:', pid)
            except Exception:
                pass
    time.sleep(2)
print(repair())
# with two GPUs, each GPU takes half of the runs (same runs and settings as run_all.py, only split in two)
HALF = {'a': 'h_holdout_reddit,h_holdout_map,e4_frac50,x_moredata', 'b': 'e4_frac25,x_authors,x_rationale'}
DRIVER = ('import sys, run_all\n'
          'keep, real = set(sys.argv[1].split(",")), run_all.run\n'
          'run_all.run = lambda name, *a, **k: real(name, *a, **k) if name in keep else True\n'
          'sys.argv = ["run_all.py", "--part", "2"] + sys.argv[2:]\n'
          'run_all.main()\n')
halves = ['a', 'b'] if NGPU >= 2 else ['all']
pos = {h: os.path.getsize(f'half_{h}.log') if os.path.exists(f'half_{h}.log') else 0 for h in halves}
procs, rest = {}, {h: b'' for h in halves}
for i, h in enumerate(halves):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i)) if NGPU >= 2 else dict(os.environ)
    keep = HALF[h] if h in HALF else HALF['a'] + ',' + HALF['b']
    procs[h] = subprocess.Popen([sys.executable, '-u', '-c', DRIVER, keep] + globals().get('EXTRA_FLAGS', []),
                                stdout=open(f'half_{h}.log', 'ab'), stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)
print('started %d set(s) of runs on %d GPU(s)' % (len(halves), NGPU), flush=True)
def show():
    for i, h in enumerate(halves):
        with open(f'half_{h}.log', 'rb') as f:
            f.seek(pos[h])
            new = f.read()
            pos[h] = f.tell()
        lines = (rest[h] + new).split(b'\n')
        rest[h] = lines.pop()          # keep an unfinished line for the next round
        for line in lines:
            print(('[GPU %d] ' % i if len(halves) > 1 else '') + line.decode('utf-8', 'replace'), flush=True)
while True:
    alive = [h for h, p in procs.items() if p.poll() is None]
    show()
    if not alive:
        break
    if time.time() - T0 > LIMIT_HOURS * 3600:
        print('!!! %.1f hours used: stopping the unfinished runs so that the finished results are kept' % LIMIT_HOURS, flush=True)
        for h in alive:
            try:
                os.killpg(procs[h].pid, signal.SIGTERM)
            except Exception as e:
                print('could not stop', h, e)
        time.sleep(20)
        show()
        break
    time.sleep(15)
print('all runs attempted after %.1f hours' % ((time.time() - T0) / 3600))