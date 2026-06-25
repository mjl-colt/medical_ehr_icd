"""生成 50 条 ICD 检索+排序模块的 mock 输入数据"""
import json, os

docs_dir = "D:/学习/medical_ehr_icd/docs"
os.makedirs(docs_dir, exist_ok=True)

def card(entity, ehr):
    return f"## {entity}\n\n**EHR语境**: {ehr[:200]}\n\n**临床含义**: {entity} 为EHR中提取的关键医学实体。\n\n**ICD编码方向**: 优先检索与{entity}直接对应的ICD-10类目，确认是否为主要诊断。"

records = [
    # ===== 内分泌/代谢 =====
    ("患者男性56岁，确诊2型糖尿病5年。近期多饮多尿加重，空腹血糖9.8mmol/L，HbA1c 8.2%。查体：BMI 28.5，双下肢无水肿。",
     [("2型糖尿病","disease","rule_diagnosis","diagnosis"),("多饮","symptom","llm","chief"),("多尿","symptom","llm","chief"),("空腹血糖9.8","check","rule_aux","auxiliary")]),

    ("女42岁，颈部增粗伴心悸手抖2月。甲功：TSH<0.01，FT3 28.5，FT4 65.2。诊断：甲亢。",
     [("甲亢","disease","rule_diagnosis","diagnosis"),("心悸","symptom","llm","chief"),("手抖","symptom","llm","chief")]),

    ("患者男性29岁。体检发现空腹血糖6.8mmol/L，OGTT 2h血糖11.2mmol/L。诊断：糖耐量异常。",
     [("糖耐量异常","disease","rule_diagnosis","diagnosis"),("空腹血糖升高","check","rule_aux","auxiliary")]),

    ("女55岁。反复发生低血糖伴意识模糊，进食后缓解。影像学示胰腺钩突部占位。考虑胰岛素瘤可能。",
     [("胰岛素瘤","disease","rule_diagnosis","diagnosis"),("低血糖","disease","rule_diagnosis","diagnosis"),("意识模糊","symptom","llm","chief")]),

    ("男67岁，突发胸骨后压榨样疼痛3小时。ECG示V1-V4 ST段弓背向上抬高，肌钙蛋白I 12.8。诊断：急性广泛前壁心肌梗死。既往高血压10年。",
     [("急性广泛前壁心肌梗死","disease","rule_diagnosis","diagnosis"),("高血压","disease","rule_history","history"),("胸骨后疼痛","symptom","llm","chief"),("肌钙蛋白升高","check","rule_aux","auxiliary")]),

    ("女性72岁。反复头晕头痛5年，测血压175/95mmHg。超声心动图示左室肥厚。诊断：高血压病3级极高危。",
     [("高血压病3级","disease","rule_diagnosis","diagnosis"),("头晕","symptom","llm","chief"),("头痛","symptom","llm","chief"),("左室肥厚","check","rule_aux","auxiliary")]),

    ("男65岁。活动后胸闷气短1年，加重伴夜间不能平卧1周。NT-proBNP 4500，LVEF 35%。诊断：慢性心力衰竭急性加重。",
     [("慢性心力衰竭急性加重","disease","rule_diagnosis","diagnosis"),("胸闷","symptom","llm","chief"),("夜间不能平卧","symptom","llm","chief"),("NT-proBNP升高","check","rule_aux","auxiliary")]),

    ("男性58岁，心悸伴脉律不齐2天，ECG示心房颤动，心室率112次/分。诊断：阵发性心房颤动。",
     [("阵发性心房颤动","disease","rule_diagnosis","diagnosis"),("心悸","symptom","llm","chief"),("脉律不齐","symptom","rule_pe","physical_exam")]),

    ("男70岁，慢性咳嗽咳痰15年，活动后气促3年，加重伴发热3天。肺功能FEV1/FVC 0.58。诊断：COPD急性加重。",
     [("COPD急性加重","disease","rule_diagnosis","diagnosis"),("慢性咳嗽","symptom","llm","chief"),("发热","symptom","llm","chief"),("FEV1/FVC降低","check","rule_aux","auxiliary")]),

    ("女28岁，反复发作性喘息2年，再发1天。接触花粉后出现胸闷、呼吸困难，双肺哮鸣音。诊断：支气管哮喘。",
     [("支气管哮喘","disease","rule_diagnosis","diagnosis"),("喘息","symptom","llm","chief"),("呼吸困难","symptom","llm","chief"),("双肺哮鸣音","check","rule_pe","physical_exam")]),

    ("男45岁，发热咳嗽咳黄痰5天。体温39.2℃，右下肺湿啰音。CT示右下肺大片实变影。诊断：社区获得性肺炎。",
     [("社区获得性肺炎","disease","rule_diagnosis","diagnosis"),("发热","symptom","llm","chief"),("咳黄痰","symptom","llm","chief"),("右下肺实变影","check","rule_aux","auxiliary")]),

    ("女62岁，干咳伴进行性呼吸困难6月。双肺底Velcro啰音。HRCT示双肺蜂窝状改变。诊断：特发性肺纤维化。",
     [("特发性肺纤维化","disease","rule_diagnosis","diagnosis"),("干咳","symptom","llm","chief"),("Velcro啰音","check","rule_pe","physical_exam")]),

    ("男35岁，反复上腹痛伴反酸嗳气3月。胃镜示胃窦部多发糜烂，Hp阳性。诊断：慢性糜烂性胃炎，幽门螺杆菌感染。",
     [("慢性糜烂性胃炎","disease","rule_diagnosis","diagnosis"),("幽门螺杆菌感染","disease","rule_diagnosis","diagnosis"),("上腹痛","symptom","llm","chief"),("反酸","symptom","llm","chief")]),

    ("男性45岁，右上腹隐痛伴纳差厌油1月。B超示重度脂肪肝，ALT 98，AST 76。诊断：非酒精性脂肪性肝炎。",
     [("非酒精性脂肪性肝炎","disease","rule_diagnosis","diagnosis"),("右上腹隐痛","symptom","llm","chief"),("ALT升高","check","rule_aux","auxiliary")]),

    ("女52岁，右上腹阵发性绞痛2小时，疼痛向右肩放射。B超示胆囊内多发结石，最大1.2cm。诊断：胆囊结石伴急性胆囊炎。",
     [("胆囊结石伴急性胆囊炎","disease","rule_diagnosis","diagnosis"),("右上腹绞痛","symptom","llm","chief"),("恶心呕吐","symptom","llm","chief"),("胆囊结石","check","rule_aux","auxiliary")]),

    ("男50岁，呕血伴黑便1天，量约500mL。乙肝肝硬化病史8年。胃镜示食管胃底静脉曲张破裂出血。诊断：肝硬化失代偿期。",
     [("肝硬化失代偿期","disease","rule_diagnosis","diagnosis"),("食管胃底静脉曲张破裂出血","disease","rule_diagnosis","diagnosis"),("呕血","symptom","llm","chief"),("黑便","symptom","llm","chief"),("腹水","check","rule_pe","physical_exam")]),

    ("男性68岁，突发右侧肢体无力伴言语不清3小时。CT示左侧基底节区低密度灶。诊断：急性脑梗死。",
     [("急性脑梗死","disease","rule_diagnosis","diagnosis"),("右侧肢体无力","symptom","llm","chief"),("言语不清","symptom","llm","chief"),("基底节区低密度灶","check","rule_aux","auxiliary")]),

    ("女32岁，反复发作性搏动性头痛3年，单侧，畏光畏声伴恶心，每月2-3次。诊断：无先兆偏头痛。",
     [("无先兆偏头痛","disease","rule_diagnosis","diagnosis"),("搏动性头痛","symptom","llm","chief"),("畏光","symptom","llm","chief"),("恶心","symptom","llm","chief")]),

    ("男75岁，双手静止性震颤伴行动迟缓2年，面部表情减少，四肢肌张力增高。诊断：帕金森病。",
     [("帕金森病","disease","rule_diagnosis","diagnosis"),("静止性震颤","symptom","llm","chief"),("行动迟缓","symptom","llm","chief"),("肌张力增高","check","rule_pe","physical_exam")]),

    ("男28岁，突发剧烈头痛伴恶心呕吐，颈项强直。CT示蛛网膜下腔出血。DSA示前交通动脉瘤。",
     [("蛛网膜下腔出血","disease","rule_diagnosis","diagnosis"),("前交通动脉瘤","disease","rule_diagnosis","diagnosis"),("剧烈头痛","symptom","llm","chief"),("颈项强直","check","rule_pe","physical_exam")]),

    ("男60岁，2型糖尿病15年，泡沫尿半年。尿蛋白+++，24h尿蛋白2.8g。eGFR 35ml/min。诊断：糖尿病肾病CKD3b期。",
     [("糖尿病肾病","disease","rule_diagnosis","diagnosis"),("2型糖尿病","disease","rule_history","history"),("泡沫尿","symptom","llm","chief"),("尿蛋白升高","check","rule_aux","auxiliary"),("eGFR降低","check","rule_aux","auxiliary")]),

    ("女26岁，尿频尿急尿痛2天。尿常规：白细胞+++，亚硝酸盐阳性。诊断：急性膀胱炎。",
     [("急性膀胱炎","disease","rule_diagnosis","diagnosis"),("尿频","symptom","llm","chief"),("尿急","symptom","llm","chief"),("尿痛","symptom","llm","chief")]),

    ("男55岁，右侧腰部疼痛伴肉眼血尿3天。B超示右肾盂结石1.5cm，右肾轻度积水。诊断：右肾结石伴肾积水。",
     [("右肾结石","disease","rule_diagnosis","diagnosis"),("肉眼血尿","symptom","llm","chief"),("肾积水","check","rule_aux","auxiliary")]),

    ("女65岁，双膝关节疼痛5年，上下楼加重。X线示关节间隙变窄，骨赘形成。诊断：双膝骨性关节炎。",
     [("双膝骨性关节炎","disease","rule_diagnosis","diagnosis"),("关节疼痛","symptom","llm","chief"),("晨僵","symptom","llm","chief")]),

    ("女48岁，双手近端指间关节及腕关节对称性肿痛3月，晨僵1小时。RF 128，抗CCP>500。诊断：类风湿关节炎。",
     [("类风湿关节炎","disease","rule_diagnosis","diagnosis"),("关节肿痛","symptom","llm","chief"),("RF升高","check","rule_aux","auxiliary"),("抗CCP阳性","check","rule_aux","auxiliary")]),

    ("女72岁，走路滑倒后右髋部疼痛无法站立。X线示右股骨颈骨折Garden IV型。有骨质疏松病史。",
     [("右股骨颈骨折","disease","rule_diagnosis","diagnosis"),("重度骨质疏松","disease","rule_history","history"),("右髋部疼痛","symptom","llm","chief")]),

    ("男30岁，反复腰痛伴晨起僵硬2年，活动后改善。HLA-B27阳性。MRI示活动性骶髂关节炎。诊断：强直性脊柱炎。",
     [("强直性脊柱炎","disease","rule_diagnosis","diagnosis"),("腰痛","symptom","llm","chief"),("HLA-B27阳性","check","rule_aux","auxiliary")]),

    ("男性62岁，体检发现右下肺占位1周。CT示3.2cm结节，边缘分叶，短毛刺征。穿刺病理示腺癌。诊断：右下肺腺癌IB期。",
     [("右下肺腺癌","disease","rule_diagnosis","diagnosis"),("肺占位","check","rule_aux","auxiliary"),("肺穿刺活检","treatment","rule_tx","treatment")]),

    ("女48岁，发现右乳肿块1月。B超BI-RADS 5类，穿刺病理：浸润性导管癌。诊断：右乳浸润性导管癌。",
     [("右乳浸润性导管癌","disease","rule_diagnosis","diagnosis"),("右乳肿块","symptom","llm","chief")]),

    ("男68岁，进行性吞咽困难伴消瘦2月。胃镜示食管中段菜花样肿块。病理：鳞状细胞癌。诊断：食管鳞状细胞癌。",
     [("食管鳞状细胞癌","disease","rule_diagnosis","diagnosis"),("进行性吞咽困难","symptom","llm","chief"),("消瘦","symptom","llm","chief")]),

    ("男58岁，体检AFP 850。乙肝携带30年。增强CT示肝右叶5cm富血供占位。诊断：原发性肝细胞癌。",
     [("原发性肝细胞癌","disease","rule_diagnosis","diagnosis"),("AFP升高","check","rule_aux","auxiliary"),("乙肝携带","disease","rule_history","history")]),

    ("女55岁，绝经后阴道不规则流血1月。B超示子宫内膜增厚12mm。宫腔镜病理：子宫内膜样腺癌。",
     [("子宫内膜样腺癌","disease","rule_diagnosis","diagnosis"),("阴道不规则流血","symptom","llm","chief")]),

    ("女28岁，停经40天，阴道少量出血伴下腹隐痛2天。B超示左侧附件区混合回声团块。诊断：异位妊娠。",
     [("异位妊娠","disease","rule_diagnosis","diagnosis"),("停经","symptom","llm","chief"),("阴道出血","symptom","llm","chief")]),

    ("女32岁，孕38周，血压160/100mmHg，尿蛋白+++，下肢浮肿。诊断：重度子痫前期。",
     [("重度子痫前期","disease","rule_diagnosis","diagnosis"),("高血压","check","rule_pe","physical_exam"),("尿蛋白","check","rule_aux","auxiliary")]),

    ("男70岁，双眼视力进行性下降2年。裂隙灯：双眼晶状体皮质混浊LOCS III>3级。诊断：老年性白内障。",
     [("老年性白内障","disease","rule_diagnosis","diagnosis"),("视力下降","symptom","llm","chief")]),

    ("男58岁，双眼胀痛伴虹视，视力下降1天。眼压：右46mmHg，左42mmHg。诊断：急性闭角型青光眼。",
     [("急性闭角型青光眼","disease","rule_diagnosis","diagnosis"),("双眼胀痛","symptom","llm","chief"),("虹视","symptom","llm","chief")]),

    ("男35岁，发热咳嗽咳痰1周，伴盗汗乏力。X线示右上肺斑片状阴影伴小空洞。痰涂片抗酸杆菌阳性。诊断：继发性肺结核。",
     [("继发性肺结核","disease","rule_diagnosis","diagnosis"),("发热","symptom","llm","chief"),("盗汗","symptom","llm","chief"),("痰抗酸杆菌阳性","check","rule_aux","auxiliary")]),

    ("男22岁，发热咽痛3天，体温39.5℃。双侧扁桃体III度肿大，表面白色脓苔。诊断：化脓性扁桃体炎。",
     [("化脓性扁桃体炎","disease","rule_diagnosis","diagnosis"),("发热","symptom","llm","chief"),("咽痛","symptom","llm","chief")]),

    ("男40岁，发热伴寒战头痛肌肉酸痛1天，体温40.1℃。甲型流感病毒阳性。诊断：甲型流行性感冒。",
     [("甲型流行性感冒","disease","rule_diagnosis","diagnosis"),("发热","symptom","llm","chief"),("寒战","symptom","llm","chief"),("肌肉酸痛","symptom","llm","chief")]),

    ("男12岁，全身反复红斑丘疹伴瘙痒3月，以肘窝腘窝为著。既往婴儿期湿疹史。诊断：特应性皮炎。",
     [("特应性皮炎","disease","rule_diagnosis","diagnosis"),("红斑丘疹","symptom","llm","chief"),("瘙痒","symptom","llm","chief")]),

    ("男35岁，全身散在红斑鳞屑5年，冬重夏轻，Auspitz征阳性。诊断：寻常型银屑病。",
     [("寻常型银屑病","disease","rule_diagnosis","diagnosis"),("红斑鳞屑","symptom","llm","chief")]),

    ("女22岁，头晕乏力面色苍白半年。Hb 68g/L，MCV 72fL。铁蛋白 5ng/mL。诊断：缺铁性贫血。",
     [("缺铁性贫血","disease","rule_diagnosis","diagnosis"),("头晕","symptom","llm","chief"),("乏力","symptom","llm","chief"),("Hb降低","check","rule_aux","auxiliary")]),

    ("男8岁，反复鼻出血皮肤瘀斑。PLT 18×10⁹/L。骨髓象：巨核细胞成熟障碍。诊断：免疫性血小板减少症。",
     [("免疫性血小板减少症","disease","rule_diagnosis","diagnosis"),("鼻出血","symptom","llm","chief"),("皮肤瘀斑","symptom","llm","chief")]),

    ("男5岁，反复耳痛发热，耳内镜示双侧鼓膜充血膨隆，声导抗B型。诊断：急性化脓性中耳炎。",
     [("急性化脓性中耳炎","disease","rule_diagnosis","diagnosis"),("耳痛","symptom","llm","chief"),("发热","symptom","llm","chief")]),

    ("男30岁，持续性鼻塞流黄涕头痛2周。CT示双侧上颌窦筛窦密度增高影。诊断：慢性鼻窦炎急性发作。",
     [("慢性鼻窦炎急性发作","disease","rule_diagnosis","diagnosis"),("鼻塞","symptom","llm","chief"),("流黄涕","symptom","llm","chief"),("头痛","symptom","llm","chief")]),

    ("女78岁，在家摔倒后左大腿疼痛畸形。既往：高血压20年，糖尿病10年，冠心病支架术后5年。X线示左股骨干骨折。",
     [("左股骨干骨折","disease","rule_diagnosis","diagnosis"),("高血压3级","disease","rule_history","history"),("2型糖尿病","disease","rule_history","history"),("冠心病","disease","rule_history","history"),("左大腿畸形","symptom","rule_pe","physical_exam")]),

    ("男性82岁，发热咳嗽3天伴呼吸困难。COPD史20年。血气：pH 7.32，PaCO₂ 58，PaO₂ 62。诊断：COPD急性加重伴II型呼吸衰竭。",
     [("COPD急性加重","disease","rule_diagnosis","diagnosis"),("II型呼吸衰竭","disease","rule_diagnosis","diagnosis"),("下呼吸道感染","disease","rule_diagnosis","diagnosis"),("PaCO₂升高","check","rule_aux","auxiliary")]),

    ("女58岁，体检CA19-9升高220。腹部CT示胰腺体尾部3.5cm占位。EUS-FNA病理：胰腺导管腺癌。",
     [("胰腺导管腺癌","disease","rule_diagnosis","diagnosis"),("CA19-9升高","check","rule_aux","auxiliary")]),

    ("男32岁，酒后剧烈呕吐后胸痛伴吞咽困难。食管造影示食管下段黏膜撕裂。诊断：Mallory-Weiss综合征。",
     [("Mallory-Weiss综合征","disease","rule_diagnosis","diagnosis"),("胸痛","symptom","llm","chief"),("剧烈呕吐","symptom","llm","chief"),("吞咽困难","symptom","llm","chief")]),

    ("男54岁，右上腹持续性胀痛伴发热3天，体温38.6℃。B超示肝右叶8cm低回声区，边界不清。血常规WBC 18.5。诊断：肝脓肿。",
     [("肝脓肿","disease","rule_diagnosis","diagnosis"),("右上腹胀痛","symptom","llm","chief"),("发热","symptom","llm","chief"),("肝右叶低回声区","check","rule_aux","auxiliary")]),
]

output = []
for i, (ehr, entities) in enumerate(records):
    normalized = []
    cards = {}
    for (raw, etype, src, sec) in entities:
        normalized.append({
            "raw": raw,
            "normalized": raw,
            "type": etype,
            "source": src,
            "section": sec,
        })
        if raw not in cards:
            cards[raw] = card(raw, ehr)

    output.append({
        "id": f"MOCK-{i+1:03d}",
        "ehr_text": ehr,
        "normalized": normalized,
        "knowledge_cards": cards,
    })

path = f"{docs_dir}/mock_pipeline_input.json"
with open(path, "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

print(f"OK: {len(output)} records -> {path}")
