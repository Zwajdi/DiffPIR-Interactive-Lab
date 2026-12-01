from pathlib import Path
import sys, subprocess, time, uuid, re, json, hashlib
import yaml
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
REPO = ROOT / 'DiffPIR'
RUNS = ROOT / 'runs'
CONFIGS = {'deblur':'deblur.yaml','sr':'sisr.yaml','inpaint':'inpaint.yaml'}

def prepare_image(image):
    return ImageOps.fit(image.convert('RGB'), (256,256))

def build_runner():
    source = (REPO/'main_ddpir.py').read_text(encoding='utf-8')
    start = source.index('    if config.task == "sr":', source.index("    test_results_ave = OrderedDict()"))
    end = source.index('    ave_psnr_sf =', start)
    assert 'lambdas = ' in source[start:end] and 'test_rho(config)' in source[start:end]
    patched = source[:start] + '    border = config.sf if config.task == "sr" else 0\n    test_results_ave = test_rho(config)\n\n' + source[end:]
    # Preserve the batch dimension when saving a single degraded image.
    patched = patched.replace('img_L = util.single2uint(img_L).squeeze()',
                              'img_L = util.single2uint(img_L)')
    compile(patched, 'lab_runner.py', 'exec')
    path = REPO/'lab_runner.py'
    path.write_text(patched, encoding='utf-8')
    return path

def run(image, task, params, report=lambda x:None):
    if not REPO.is_dir(): raise RuntimeError('Cloner DiffPIR selon le README.')
    cfg = yaml.safe_load((REPO/'configs'/CONFIGS[task]).read_text())
    cfg.update(params)
    checkpoint = REPO/'model_zoo'/(cfg['model_name']+'.pt')
    if not checkpoint.is_file(): raise RuntimeError(f'Poids manquants : {checkpoint}')
    name = 'lab_'+uuid.uuid4().hex[:12]
    folder = RUNS/name; folder.mkdir(parents=True)
    input_dir = REPO/'testsets'/name; input_dir.mkdir(parents=True)
    image = prepare_image(image); image.save(input_dir/'reference.png'); image.save(folder/'reference.png')
    cfg.update(cwd=str(REPO),testset_name=name,batch_size=1,save_L=True,save_E=True,generate_mode='DiffPIR',iter_num_U=1)
    config_path = folder/'config.yaml'; config_path.write_text(yaml.safe_dump(cfg),encoding='utf-8')
    runner = build_runner(); begin=time.perf_counter()
    with (folder/'console.log').open('w',encoding='utf-8') as log:
        with subprocess.Popen([sys.executable,'-u',str(runner),'--opt',str(config_path)],cwd=REPO,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace') as p:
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
    logs=(folder/'console.log').read_text(encoding='utf-8')+'\n'+'\n'.join(p.read_text(errors='replace') for p in out.glob('*.log'))
    def metric(pattern):
        values=re.findall(pattern,logs); return float(values[-1]) if values else None
    result=dict(run=name,task=task,image_id=hashlib.sha256(image.tobytes()).hexdigest()[:12],seconds=elapsed,psnr=metric(r'Average PSNR of .*?([\d.]+) dB'),lpips=metric(r'Average LPIPS of .*?:\s*([\d.]+)'),**params)
    (folder/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result

def history():
    return [json.loads(p.read_text()) for p in sorted(RUNS.glob('*/result.json'))]
