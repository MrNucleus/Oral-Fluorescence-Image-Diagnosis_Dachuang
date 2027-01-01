"""Build the aggregate-only Chinese report after the independent local audit."""
from joint5 import CLASSES, ROOT, write
from joint5_bundle import read


def render(run):
    lock=read(run/'selection.json')
    scores=read(run/'metrics.json')
    info=read(run/'resnet.json')
    audit=read(run/'audit.json')
    check=read(run/'bundle_check.json')
    state=read(ROOT/'reports/joint5'/run.name/'status.json')
    cfg=read(run/'config.json')
    name=lock['winner']
    conclusion='保留上轮三模型组合，延长训练未带来符合筛选条件的改进。' if name=='Previous' else (
        f"新 ResNet-50 在最终组合中占 {lock['weights'][2]:.0%}，其余来自上轮组合。"
        if name.startswith('Blend') else '入选模型为本轮长程 ResNet-50。')
    h=scores['Hunan']
    pool=scores['合并']
    lines=[f'# 公开口腔照片五分类验收对照 · {run.name[:8]}','',
        f"实际训练 **{info['epochs']} 轮**，按验证损失选择第 **{info['epoch']} 轮**权重。{conclusion}",'',
        f"[训练曲线和混淆矩阵](index.html) · [PyCharm 使用说明](../../../docs/联合训练与看板.md)",'',
        '## 性能目标','',
        '按实际公开标签评估，沿用指导书第 7.2 节的三项性能目标。湖南是唯一单独覆盖五类的来源，作为主评估集。三源合并按图统计，作为补充。宏 AUC 按每类对其余类别分别计算后等权平均。达标判断使用未舍入的值。','',
        '| 范围 | 指标 | 目标 | 上轮组合 | 本轮入选 | 达标情况 |','|---|---|---:|---:|---:|---|']
    for source in ['Hunan','合并']:
        r=scores[source]
        for k,label in [('acc','准确率'),('f1','宏 F1'),('auc','宏 AUC')]:
            fmt='.2%' if k=='acc' else '.4f'
            delta=r[k]-cfg['thresholds'][k]
            gap=f'{abs(delta)*100:.2f} 个百分点' if k=='acc' else f'{abs(delta):.4f}'
            text='达到' if delta>=0 else '还差 '+gap
            lines.append(f"| {source} · {r['n']} 张 | {label} | ≥ {cfg['thresholds'][k]:{fmt}} | {r['previous'][k]:{fmt}} | {r[k]:{fmt}} | {text} |")
    lines.extend(['',f"湖南正确 {round(h['acc']*h['n'])}/189 张，达到 90% 需要至少 171 张，还差 {h['needed']} 张。Cohen κ 为 {h['kappa']:.4f}。三源合并正确 {round(pool['acc']*pool['n'])}/638 张，其中有 {pool['recalls']['Normal']['n']} 张正常照片，合并准确率受类别构成影响。",'',
        '## 数据与各类表现','',
        '| 类别 | 训练 | 验证 | 留出 | 湖南命中 | 合并命中 | 合并召回率 |','|---|---:|---:|---:|---:|---:|---:|'])
    for c,label in zip(CLASSES,['正常','白斑','扁平苔藓','黏膜下纤维化','广义口腔癌']):
        n=state['class_counts'][c]
        a,b=h['recalls'][c],pool['recalls'][c]
        lines.append(f"| {label} {c} | {n['train']} | {n['val']} | {n['test']} | {a['hit']}/{a['n']} | {b['hit']}/{b['n']} | {b['hit']/b['n']:.2%} |")
    lines.extend(['','纳入 3,935 张，按冻结清单划分为 2,739 张训练、558 张验证、638 张留出。原清单另有 76 张标记为排除，未计入以上数量。',''])
    ca=pool['recalls']['OCA']
    if ca['hit']<ca['old']:
        lines.extend([f"**广义口腔癌召回下降。** 上轮命中 {ca['old']}/{ca['n']}（{ca['old']/ca['n']:.2%}），本轮命中 {ca['hit']}/{ca['n']}（{ca['hit']/ca['n']:.2%}）。后续优化需用验证集检查该类召回，并保留独立样本复核，避免在已查看的留出集上调参。",''])
    for dataset in ('Hunan','合并'):
        cm=scores[dataset]['matrix']
        pairs=sorted([(n,i,j) for i,row in enumerate(cm) for j,n in enumerate(row) if i!=j and n],reverse=True)
        errors='，'.join(f'{CLASSES[i]} → {CLASSES[j]} 共 {n} 张' for n,i,j in pairs[:3])
        if errors:
            lines.append(f'- {dataset} 常见误分为 {errors}。')
    for s in ['OralTriD','SMART-OM']:
        r=scores[s]
        counts='，'.join(f"{c} 命中 {v['hit']}/{v['n']}" for c,v in r['recalls'].items())
        lines.append(f"- {s} 留出 {r['n']} 张，{counts}。")
    lines.extend(['',f"SMART-OM 的训练和验证图只有正常类。留出的 20 张 OCA 中有 {scores['SMART-OM']['matrix'][4][0]} 张被预测为正常。三源都参与过训练，同一留出划分已多次用于历史比较，无法确认所有患者跨集合独立。结论限于本批普通口腔照片。",'',
        '## 训练与选模','',
        f"与上一轮的 18 轮相比，本轮上限提高至 100。分类头 20 轮、局部解冻 40 轮、全网微调最多 40 轮。最后阶段连续 10 轮未改善则停止。本次{'触发早停' if info['stopped_early'] else '跑满上限'}。种子 42，Adam 分阶段余弦降学习率，标签平滑 0.1，Dropout 0.5。每轮每类抽取 320 次，累计 {info['draws']:,} 次，覆盖全部训练图片。",'',
        '先按类别和来源平衡的验证交叉熵选择轮次。再要求湖南验证集白斑和口腔癌各最多少命中 1 张，宏 F1 最多下降 0.01。通过者中选损失最低者，仅入选模型复核留出集。','',
        '| 候选 | 验证损失 ↓ | 湖南验证宏 F1 | OLK | OCA | 结果 |','|---|---:|---:|---:|---:|---|'])
    for c in lock['candidates']:
        verdict='入选' if name==c['name'] else ('通过' if c['eligible'] else '未通过')
        lines.append(f"| {c['name']} | {c['ce']:.4f} | {c['h_f1']:.4f} | {c['olk']}/36 | {c['oca']}/37 | {verdict} |")
    lines.extend(['','Previous 为上轮组合，Long 为本轮 ResNet-50，TTA 对原图与水平翻转图取平均，Blend 的数字为新模型在分类分数中的百分比权重。','',
        '## 其他验收证据','',
        f"- 本机复核通过。打包权重重载后，{check['matched']}/{check['n']} 张验证图类别一致。另已从逐图记录重算验证筛选和 {audit['holdout']} 张留出预测的各项指标。尚未在全新环境从头复训，代码可复现性 100% 待核验。",
        f"- 单图演示支持本地选图、五类分数和 Grad-CAM。抽取 {audit['cam_examples']} 张验证图检查 CPU 热图与分类输出，最大分数绝对差为 {audit['max_cam_score_error']:.2g}。热图说明模型关注区域，未验证病灶定位准确性。",
        '- 已有运行说明、训练曲线、划分计数、对照表和混淆矩阵。结题报告、最终答辩材料及完整交付清单仍需逐项核验，文档完整性 100% 暂不判定。',''])
    write(ROOT/'reports/joint5'/run.name/'公开数据验收对照.md','\n'.join(lines))
