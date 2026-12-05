"""Compare the image-only CLI against full-evaluation outputs, with identical batch size."""
import gc,json,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
import numpy as np
from transprobe.common import read_json,atomic_json,setup
from transprobe.data.image_io import rows_for
from transprobe.metrics.fast_metrics import category_metrics
assert (root/'audit/evaluation_complete.json').is_file()
rows=rows_for('MVTec');category=sorted({r['class_name'] for r in rows})[0]
rows=[r for r in rows if r['class_name']==category][:32];assert len(rows)==32
folder=root/'results/raw/MVTec'/category.replace('/','_')
expected_scores=read_json(folder/'scores.json')
assert expected_scores['ids'][:32]==[r['id'] for r in rows]
images=[str(Path(r['root'])/r['image_path']) for r in rows];results={}
setup()
for arm in ['window_anchor','B_intervened','D_response']:
    output=root/'audit'/('raw_cli_'+arm);output.mkdir(parents=True,exist_ok=True)
    command=[sys.executable,str(root/'tools/predict.py'),'--images',*images,'--category',category,'--arm',arm,'--output',str(output)]
    with (output/'run.log').open('w') as log:subprocess.run(command,cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
    predicted=np.load(output/'prediction.npz');expected=np.load(folder/(arm+'.npy'),mmap_mode='r')[:32]
    image_error=float(np.max(np.abs(predicted['image_logits']-np.asarray(expected_scores['image_scores']['global_local'][:32]))))
    pixel_error=float(np.max(np.abs(predicted['pixel_logits']-expected)))
    metadata=read_json(output/'metadata.json')
    assert metadata['target_labels_or_masks_used'] is False
    assert metadata['checkpoint_sha256']==expected_scores['checkpoint_sha256']
    assert image_error<1e-4 and pixel_error<1e-4,(arm,image_error,pixel_error)
    results[arm]=dict(images=32,max_image_logit_error=image_error,max_pixel_logit_error=pixel_error,
                     labels_or_masks_passed_to_cli=False,checkpoint_hashes_match=True)
    # Labels/masks enter only this independent metric audit, after CLI inference.
    masks=np.load(folder/'masks.npy',mmap_mode='r')[:32]
    assert masks.any() and not masks.all()
    _,metric_audit=category_metrics(expected_scores['labels'][:32],expected_scores['image_scores']['global_local'][:32],
                                    masks,predicted['pixel_logits'],verify=True)
    results[arm]['real_data_metric_reference_check']=metric_audit
    del predicted,expected;gc.collect()
record=dict(passed=True,dataset='MVTec',category=category,results=results,tolerance=1e-4,
    scope='Independent raw-image CLI, window_anchor-only, intervened-only B and response D; shared fused detection; identical first batch of32. No target labels/masks passed to model.')
atomic_json(root/'audit/inference_verification.json',record);print(json.dumps(record),flush=True)
