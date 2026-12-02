from pathlib import Path
import sys, subprocess, time, uuid, re, json, hashlib
import yaml
from PIL import Image, ImageOps

ROOT = Path(sys.executable).resolve().parent if getattr(sys, 'frozen', False) else Path(__file__).resolve().parent
BUNDLE_ROOT = Path(getattr(sys, '_MEIPASS', ROOT))
REPO = BUNDLE_ROOT / 'DiffPIR'
RUNS = ROOT / 'runs'
CONFIGS = {'deblur':'deblur.yaml','sr':'sisr.yaml','inpaint':'inpaint.yaml'}

def prepare_image(image):
    return ImageOps.fit(image.convert('RGB'), (256,256))

def _make_result_record(run_name, task, image, elapsed, psnr, lpips, params):
    return {
        **params,
        'run': run_name,
        'task': task,
        'image_id': hashlib.sha256(image.tobytes()).hexdigest()[:12],
        'seconds': elapsed,
        'psnr': psnr,
        'lpips': lpips,
    }

def _save_process_strip(frame_paths, destination):
    frames = []
    for path in frame_paths:
        with Image.open(path) as image:
            frames.append(image.convert('RGB').copy())
    if not frames:
        return None
    height = max(image.height for image in frames)
    resized = [
        image.resize(
            (max(1, round(image.width * height / image.height)), height),
            Image.Resampling.LANCZOS,
        )
        for image in frames
    ]
    strip = Image.new('RGB', (sum(image.width for image in resized), height))
    x = 0
    for image in resized:
        strip.paste(image, (x, 0))
        x += image.width
    strip.save(destination)
    return destination

def _patched_runner_source(source):
    start = source.index('    if config.task == "sr":', source.index("    test_results_ave = OrderedDict()"))
    end = source.index('    ave_psnr_sf =', start)
    if 'lambdas = ' not in source[start:end] or 'test_rho(config)' not in source[start:end]:
        raise RuntimeError('Structure inattendue dans main_ddpir.py : balayage de paramètres introuvable.')
    patched = source[:start] + '    border = config.sf if config.task == "sr" else 0\n    test_results_ave = test_rho(config)\n\n' + source[end:]
    loop_marker = '            # reverse diffusion for one image from random noise\n            for i in range(len(seq)):\n'
    if patched.count(loop_marker) != 1:
        raise RuntimeError('Structure inattendue dans main_ddpir.py : boucle de diffusion introuvable.')
    patched = patched.replace(
        loop_marker,
        '            # reverse diffusion for one image from random noise\n'
        '            lab_process_positions = set(np.linspace(0, len(seq) - 1, min(12, len(seq)), dtype=int).tolist())\n'
        '            lab_process_frames = []\n'
        '            for i in range(len(seq)):\n',
        1,
    )
    process_marker = '                # save the process\n                x_0 = (x/2+0.5)\n\n            total_num += batch_size'
    if patched.count(process_marker) != 1:
        raise RuntimeError('Structure inattendue dans main_ddpir.py : point de capture des étapes introuvable.')
    patched = patched.replace(
        process_marker,
        '                # save the process\n'
        '                x_0 = (x/2+0.5)\n'
        '                if i in lab_process_positions:\n'
        '                    lab_process_frames.append(util.tensor2uint_batch(x_0.detach())[0])\n\n'
        '            for process_index, process_frame in enumerate(lab_process_frames):\n'
        '                util.imsave(process_frame, os.path.join(config.E_path, f"lab_process_{process_index:02d}_{names[0]}"))\n\n'
        '            total_num += batch_size',
        1,
    )
    # Preserve the batch dimension when saving a single degraded image.
    patched = patched.replace('img_L = util.single2uint(img_L).squeeze()',
                              'img_L = util.single2uint(img_L)')
    compile(patched, 'lab_runner.py', 'exec')
    return patched

def build_runner():
    source = (REPO/'main_ddpir.py').read_text(encoding='utf-8')
    patched = _patched_runner_source(source)
    path = REPO/'lab_runner.py'
    path.write_text(patched, encoding='utf-8')
    return path

def run(image, task, params, report=lambda x:None):
    if not REPO.is_dir(): raise RuntimeError('Cloner DiffPIR selon le README.')
    cfg = yaml.safe_load((REPO/'configs'/CONFIGS[task]).read_text())
    cfg.update(params)
    checkpoint = REPO/'model_zoo'/(cfg['model_name']+'.pt')
    if not checkpoint.is_file():
        raise RuntimeError(
            f'Poids manquants : {checkpoint}\n'
            f'Téléchargez un checkpoint depuis {REPO}/model_zoo/README.md '
            'et placez-le dans model_zoo.'
        )
    name = 'lab_'+uuid.uuid4().hex[:12]
    folder = RUNS/name; folder.mkdir(parents=True)
    input_dir = REPO/'testsets'/name; input_dir.mkdir(parents=True)
    image = prepare_image(image); image.save(input_dir/'reference.png'); image.save(folder/'reference.png')
    cfg.update(cwd=str(REPO),testset_name=name,batch_size=1,save_L=True,save_E=True,generate_mode='DiffPIR',iter_num_U=1)
    config_path = folder/'config.yaml'; config_path.write_text(yaml.safe_dump(cfg),encoding='utf-8')
    runner = build_runner(); begin=time.perf_counter()
    with (folder/'console.log').open('w',encoding='utf-8') as log:
        command = (
            [sys.executable, '--diffpir-worker', str(runner), '--opt', str(config_path)]
            if getattr(sys, 'frozen', False)
            else [sys.executable, '-u', str(runner), '--opt', str(config_path)]
        )
        process_options = {}
        if getattr(sys, 'frozen', False):
            process_options['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        with subprocess.Popen(command,cwd=REPO,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',**process_options) as p:
            for line in p.stdout:
                log.write(line); log.flush(); report(line.rstrip())
            code=p.wait()
    elapsed=time.perf_counter()-begin
    if code: raise RuntimeError(f'DiffPIR a échoué ({code}). Journal : {folder}/console.log')
    outputs=list((REPO/'results').glob(name+'_*'))
    if len(outputs)!=1: raise RuntimeError(f'Dossier résultat introuvable : {name}')
    out=outputs[0]
    restored=list(out.glob(cfg['model_name']+'_x*')); degraded=list(out.glob('LR_x*'))
    if not restored or not degraded: raise RuntimeError(f'Images absentes : {out}')
    Image.open(restored[0]).save(folder/'restored.png'); Image.open(degraded[0]).save(folder/'degraded.png')
    _save_process_strip(sorted(out.glob('lab_process_*')), folder/'process.png')
    logs=(folder/'console.log').read_text(encoding='utf-8')+'\n'+'\n'.join(p.read_text(errors='replace') for p in out.glob('*.log'))
    def metric(pattern):
        values=re.findall(pattern,logs); return float(values[-1]) if values else None
    result = _make_result_record(
        name,
        task,
        image,
        elapsed,
        metric(r'Average PSNR of .*?([\d.]+) dB'),
        metric(r'Average LPIPS of .*?:\s*([\d.]+)'),
        params,
    )
    (folder/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result

def history():
    return [json.loads(p.read_text()) for p in sorted(RUNS.glob('*/result.json'))]
