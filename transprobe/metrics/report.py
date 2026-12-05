import csv,html,json,math
from transprobe.common import ROOT,NAMES,DETECTORS,TARGETS,read_json,atomic_json

def main():
    assert (ROOT/'audit/evaluation_complete.json').exists()
    prior={v:{(r['dataset'],r['metric']):r for r in read_json(ROOT/f'references/{v}_comparison.json')['rows']} for v in ['v31','v32']}
    references={'v28':('v32','v28'),'v31_D':('v31','D_response'),'v32_static':('v32','static'),'v32_A':('v32','A_static'),'v32_B':('v32','B_intervened'),'v32_D':('v32','D_response')}
    rows=[];category_rows=[];detection_rows=[];detection_category_rows=[]
    for dataset in TARGETS:
        records=[read_json(p) for p in sorted((ROOT/'results/raw'/dataset).glob('*/metrics.json'))];assert records
        for record in records:
            for name in NAMES:category_rows.append(dict(dataset=dataset,category=record['category'],arm=name,images=record['images'],**record['metrics'][name]))
            for name in DETECTORS:detection_category_rows.append(dict(dataset=dataset,category=record['category'],readout=name,images=record['images'],**record['detection_metrics'][name]))
        for metric in ['I_AUROC','I_AP','P_AUROC','PRO']:
            selected=[r for r in records if metric in r['metrics']['global_static']]
            if not selected:continue
            ref={name:prior[v][dataset,metric][key] for name,(v,key) in references.items()}
            row=dict(dataset=dataset,metric=metric,images=sum(r['images'] for r in records),**ref)
            for name in NAMES:row[name]=math.fsum(r['metrics'][name][metric] for r in selected)/len(selected)
            rows.append(row)
            if metric.startswith('I_'):
                drow=dict(dataset=dataset,metric=metric,images=row['images'],**ref)
                for name in DETECTORS:drow[name]=math.fsum(r['detection_metrics'][name][metric] for r in selected)/len(selected)
                detection_rows.append(drow)
    assert len(rows)==40 and len(detection_rows)==18
    def aggregate(table,names):
        result=[]
        for metric in ['I_AUROC','I_AP','P_AUROC','PRO']:
            values=[r for r in table if r['metric']==metric]
            if values:result.append(dict(metric=metric,datasets=len(values),**{name:math.fsum(r[name] for r in values)/len(values) for name in [*references,*names]}))
        return result
    aggregates=aggregate(rows,NAMES);detection_aggregates=aggregate(detection_rows,DETECTORS)
    plan=read_json(ROOT/'configs/analysis_plan.json');comparisons={};detection_comparisons={}
    for candidate,baseline in plan['contrasts']:
        local={r['dataset']:{m:next(s[candidate]-s[baseline] for s in rows if s['dataset']==r['dataset'] and s['metric']==m) for m in ['P_AUROC','PRO']} for r in rows if r['metric']=='P_AUROC'}
        delta={r['metric']:r[candidate]-r[baseline] for r in aggregates}
        comparisons[candidate+'_minus_'+baseline]=dict(candidate=candidate,baseline=baseline,macro_delta_pp=delta,datasets_both_positive=sum(all(v>0 for v in x.values()) for x in local.values()),per_dataset_delta_pp=local,both_localization_macro_positive=delta['P_AUROC']>0 and delta['PRO']>0)
    for candidate,baseline in plan['detection_contrasts']:
        local={r['dataset']:{m:next(s[candidate]-s[baseline] for s in detection_rows if s['dataset']==r['dataset'] and s['metric']==m) for m in ['I_AUROC','I_AP']} for r in detection_rows if r['metric']=='I_AUROC'}
        delta={r['metric']:r[candidate]-r[baseline] for r in detection_aggregates}
        detection_comparisons[candidate+'_minus_'+baseline]=dict(macro_delta_pp=delta,per_dataset_delta_pp=local,datasets_both_positive=sum(all(v>0 for v in x.values()) for x in local.values()))
    domains={name:aggregate([r for r in rows if r['dataset'] in datasets],NAMES) for name,datasets in plan['domains'].items()}
    result=dict(complete=True,seed=0,checkpoint='fixed_epoch10_each_stage',primary_candidate=plan['primary'],rows=rows,aggregates=aggregates,comparisons=comparisons,detection_rows=detection_rows,detection_aggregates=detection_aggregates,detection_comparisons=detection_comparisons,domains=domains,interpretation='Single-seed developmental experiment. All localization readouts share the replayed v32 fused detector; global/local/legacy are explicit image readouts. No target selection. Historical checkpoints never initialize this run.')
    atomic_json(ROOT/'results/comparison.json',result)
    tables=[('comparison.csv',rows),('aggregates.csv',aggregates),('per_category.csv',category_rows),('detection_comparison.csv',detection_rows),('detection_aggregates.csv',detection_aggregates),('detection_per_category.csv',detection_category_rows)]
    for filename,table in tables:
        keys=list(dict.fromkeys(k for r in table for k in r))
        with (ROOT/'results'/filename).open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(table)
    def table(values):
        keys=list(values[0]);thead=''.join('<th>'+html.escape(k)+'</th>' for k in keys)
        body=''.join('<tr>'+''.join('<td>'+html.escape(f'{r[k]:.4f}' if isinstance(r[k],float) else str(r[k]))+'</td>' for k in keys)+'</tr>' for r in values)
        return '<div class="scroll"><table><thead><tr>'+thead+'</tr></thead><tbody>'+body+'</tbody></table></div>'
    content='<!doctype html><meta charset="utf-8"><title>TransProbe v33</title><style>body{font:16px system-ui;max-width:1700px;margin:36px auto;padding:0 20px;color:#182b3a}table{border-collapse:collapse;width:100%}th,td{padding:9px;border-bottom:1px solid #d4dce4;text-align:right}th{background:#e9f0f5}.scroll{overflow:auto;margin:24px 0}p{line-height:1.7}</style>'
    content+='<h1>v33：局部窗口与保留幅度的配对响应</h1><p>VisA全部10821源图、seed0、无验证集，四阶段固定第10轮，全局/局部检测重建v32。主模型预定为D响应定位＋全局局部融合检测。全部定位对照共享融合检测结果；global/local是同一检测模型的读出，非独立训练对照。14个目标数据集完整推理，旧权重仅供比较。</p>'
    content+='<h2>主实验宏平均</h2>'+table(aggregates)+'<h2>检测读出宏平均</h2>'+table(detection_aggregates)+'<h2>逐数据集</h2>'+table(rows)+'<h2>逐数据集检测分解</h2>'+table(detection_rows)
    (ROOT/'results/report.html').write_text(content,encoding='utf8');print(json.dumps(dict(aggregates=aggregates,detection_aggregates=detection_aggregates,comparisons=comparisons,detection_comparisons=detection_comparisons)),flush=True)

if __name__=='__main__':main()
