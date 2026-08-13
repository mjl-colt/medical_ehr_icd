# -*- coding: utf-8 -*-
"""Generate expanded case notes for the first 100 entries of CHIP-CDN_train_id.json."""
import json, random, os

random.seed(42)

INPUT  = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'CHIP-CDN_train_id.json')
OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'CHIP-CDN_train_expanded_100.json')


def parse_diag(nr):
    return [d.strip().strip('"').strip() for d in nr.split('##') if d.strip().strip('"').strip()]


def demo():
    age = random.choice([random.randint(28, 45), random.randint(46, 62), random.randint(63, 82)])
    gender = random.choice(['男性', '女性'])
    eth = random.choice(['白种人', '黄种人', '黑种人'])
    return age, gender, eth


def fmt(hist, comp, tests, diag, ehr, doc, treat, disch, age, gender, eth):
    return '\n'.join([
        hist, comp, tests,
        diag + '。"' + ehr + '"',
        doc, treat, disch,
        str(age) + '岁', gender, eth
    ])


def cat(text, nr):
    c = text + ' ' + nr
    if any(k in c for k in ['癌','肿瘤','恶性','腺癌','鳞癌','淋巴瘤','继发','转移瘤','转移性','放疗','化疗','放射治疗','巨细胞瘤','上皮内瘤','原位癌','造口','灌注','中医治疗','维持性化学','根治','电切','颅骨良性','脑膜良性','管状腺瘤','标记物','MT','介入术','造瘘','适形','陀螺刀']):
        return 'onc'
    if any(k in c for k in ['心梗','心绞痛','冠心病','心功能','心肌','冠脉','冠状动脉','心脏','高血压性心脏病','心功','卵圆孔']):
        return 'card'
    if any(k in c for k in ['脑','神经','头痛','头晕','脊髓','吉兰','脱髓鞘','脑病','脑室','神经症','静脉窦','坐骨神经','周围神经','多发性神经','吞咽','肢体无力','脊膜','栓系']):
        return 'neuro'
    if any(k in c for k in ['宫颈','子宫','外阴','阴道','不孕','CIN','上皮内低','上皮内中','挖空','累及腺体']):
        return 'gyn'
    if any(k in c for k in ['膀胱','输尿管','前列腺','结石','泌尿','肾','尿道']):
        return 'uro'
    if any(k in c for k in ['胃','肠','肝','胆','胰','食管','腹泻','结肠','直肠','腹水','胸水','消化道','糜烂性胃炎','浅表性胃炎','萎缩性胃炎','肠化生','肠易激','肠激惹','结肠炎','反流','胃窦','十二指肠']):
        return 'gi'
    if any(k in c for k in ['糖尿病','甲状腺','甲状旁腺','代谢','低血糖','尿酸','高尿酸']):
        return 'endo'
    if any(k in c for k in ['贫血','白细胞','红细胞','造血','骨髓','粒细胞','再生障碍','移植','淋巴瘤']):
        return 'hem'
    if any(k in c for k in ['肺','呼吸道','胸腔','气胸','积血','积气','胸腔积液','纵隔']):
        return 'resp'
    if any(k in c for k in ['喉','扁桃体','咽','舌','内耳','迷路','沟纹']):
        return 'ent'
    if any(k in c for k in ['眼','眼压','视网膜','散粒肿','霰粒肿','睑板腺','高眼压']):
        return 'eye'
    if any(k in c for k in ['皮肤','褥疮','压疮','擦伤','疖肿','囊肿','皮炎','皮损','皮肤缺损','软组织']):
        return 'derm'
    if any(k in c for k in ['关节炎','结缔组织','风湿','痹症','强直','重叠综合','肩手综合','肩手症候']):
        return 'rheum'
    if any(k in c for k in ['动脉','静脉','闭塞','血管','足背动脉','动静脉']):
        return 'vasc'
    if any(k in c for k in ['骨','关节','骨折','脊柱','退变','半月板','椎间盘','髋','膝','肩','肘','腕','踝','脱位','脱臼','挛缩','骨坏死','骶','椎','退行性','跟骨','弓峡','隐裂','髓核','钙盐','胫腓','撕脱']):
        return 'ortho'
    if any(k in c for k in ['精神','偏执']):
        return 'psych'
    if any(k in c for k in ['发育','新生儿','先天','小头','胎儿','儿保','精神运动']):
        return 'ped'
    if any(k in c for k in ['损伤','挫伤','刺伤','裂伤','外伤','软腭','开放性']):
        return 'trauma'
    if any(k in c for k in ['药物','不良反应','药害']):
        return 'pharm'
    if any(k in c for k in ['发热','感染','布氏']):
        return 'inf'
    return 'gen'

def gen_onc(text, nr, diags):
    age, gender, eth = demo()
    primary = diags[0] if diags else text
    all_diag = '、'.join(diags) if len(diags) > 1 else primary
    c = text + ' ' + nr
    is_post = any(k in c for k in ['术后','放疗后','化疗后','介入术','中医治','灌注','维持性','适形','陀螺刀','造口','造瘘','移植后','切除'])
    if is_post:
        if '乳腺' in c: ct = '乳腺癌'
        elif '结肠' in c or '直肠' in c: ct = '结直肠癌'
        elif '肝' in c: ct = '肝癌'
        elif '卵巢' in c: ct = '卵巢癌'
        elif '盆腔' in c: ct = '盆腔肿瘤'
        elif '喉' in c: ct = '喉癌'
        else: ct = '恶性肿瘤'
        hist = f'患者有{ct}病史，曾接受规范治疗，现来院复查评估治疗效果。'
        comp = '患者一般情况可，无明显不适主诉。部分患者报告轻度乏力和食欲下降。'
        tests = '影像学检查（CT/MRI）评估治疗后病灶变化情况。肿瘤标志物检测监测有无复发。血常规及肝肾功能评估治疗安全性。'
        doc = '医生注意到患者治疗后恢复情况良好，未见明显复发或转移征象。'
        treat = '建议患者继续定期随访，根据复查结果决定是否需要调整治疗方案。'
        disch = '出院时，患者病情稳定。建议患者按计划定期复查，注意营养和休息。'
    elif '乳腺' in c:
        side = '右侧' if '右' in c else ('左侧' if '左' in c else '')
        s = (side + '乳腺') if side else '乳腺'
        hist = f'患者{s}发现肿块已数月，近期肿块增大并伴有局部皮肤改变，遂来院就诊。'
        comp = f'患者主诉{s}可触及一质硬肿块，边界欠清，活动度差，局部皮肤可见橘皮样改变。同侧腋窝淋巴结可触及肿大。'
        tests = f'乳腺超声及钼靶检查提示{s}占位性病变，BI-RADS分类为5类。穿刺活检病理确诊为乳腺恶性肿瘤。'
        doc = f'医生注意到患者{s}肿块质地坚硬，与周围组织粘连固定。同侧腋窝可触及肿大淋巴结。'
        treat = f'建议患者行{s}乳腺癌根治术，根据术后病理分期决定是否辅以化疗、放疗或内分泌治疗。'
        disch = f'出院时，患者{s}术后恢复良好。建议患者按计划完成后续辅助治疗，定期复查。'
    elif '结肠' in c or '直肠' in c:
        loc = '升结肠' if '升结肠' in c else ('横结肠' if '横结肠' in c else ('直肠' if '直肠' in c else '结肠'))
        hist = '患者近数月来出现排便习惯改变，伴有便血和体重下降，遂来院就诊。'
        comp = '患者主诉排便次数增多，粪便变细，间歇性便血，伴有腹部隐痛和腹胀。近期体重下降约5公斤。'
        tests = f'结肠镜检查发现{loc}占位性病变，活检病理提示腺癌。腹部CT评估有无远处转移。CEA升高。'
        doc = '医生注意到患者腹部可触及包块，有轻压痛。患者面色苍白，呈轻度贫血貌。'
        treat = f'建议患者行{loc}癌根治切除术，根据术后病理分期决定是否辅以化疗。'
        disch = f'出院时，患者{loc}癌术后恢复良好。建议患者定期复查结肠镜及肿瘤标志物。'
    elif '肝' in c or 'MT' in c:
        hist = '患者有慢性肝病史，近期出现肝区疼痛和体重下降，影像学检查发现肝占位，遂来院就诊。'
        comp = '患者主诉右上腹持续性胀痛，伴有食欲减退、乏力和体重下降。皮肤巩膜轻度黄染。'
        tests = '腹部增强CT及MRI提示肝内占位性病变，呈"快进快出"强化表现。AFP显著升高。'
        doc = '医生注意到患者肝区叩击痛阳性，右上腹可触及肿大的肝脏边缘。有慢性肝病面容。'
        treat = '建议患者行肝动脉化疗栓塞术（TACE），根据肿瘤情况评估手术切除或射频消融。'
        disch = '出院时，患者肝区疼痛有所缓解。建议患者定期复查腹部影像学及AFP水平。'
    elif '膀胱' in c:
        hist = '患者出现无痛性肉眼血尿，反复发作，遂来院就诊。'
        comp = '患者主诉间歇性无痛性全程肉眼血尿，偶伴有尿频、尿急。无腰痛及发热。'
        tests = '泌尿系超声及CT提示膀胱占位性病变。膀胱镜检查见膀胱内菜花样新生物，活检病理确诊为尿路上皮癌。'
        doc = '医生注意到患者膀胱区无压痛，双合诊未触及明显包块。患者一般情况尚可。'
        treat = '建议患者行经尿道膀胱肿瘤电切术（TURBT），根据病理分期决定是否辅以膀胱灌注化疗。'
        disch = '出院时，患者血尿消失，排尿功能正常。建议患者定期复查膀胱镜，按计划行膀胱灌注治疗。'
    elif '宫颈' in c or '子宫' in c:
        hist = '患者出现异常阴道出血或接触性出血，妇科检查发现宫颈病变，遂来院就诊。'
        comp = '患者主诉接触性阴道出血，阴道分泌物增多且带有异味。下腹部偶有隐痛。'
        tests = '妇科检查见宫颈菜花样新生物或糜烂面。宫颈活检病理确诊。盆腔MRI评估浸润深度及淋巴结情况。'
        doc = '医生注意到患者宫颈触之易出血，宫旁组织浸润情况需评估。'
        treat = '建议患者根据分期行广泛性子宫切除术或放化疗综合治疗。'
        disch = '出院时，患者阴道出血停止。建议患者定期复查，按计划完成后续治疗。'
    elif '卵巢' in c:
        hist = '患者发现盆腔包块，伴有腹胀和腹围增大，遂来院就诊。'
        comp = '患者主诉下腹部胀痛，腹围逐渐增大，食欲减退。偶有尿频。'
        tests = '盆腔超声及CT提示附件区囊实性占位，伴有腹水。肿瘤标志物CA125显著升高。'
        doc = '医生注意到患者腹部膨隆，移动性浊音阳性。盆腔检查可触及附件区包块。'
        treat = '建议患者行肿瘤细胞减灭术，术后辅以铂类为基础的化疗。'
        disch = '出院时，患者腹胀减轻，腹水减少。建议患者按周期完成化疗，定期复查。'
    elif '前列腺' in c:
        gender = '男性'
        hist = '患者因体检发现PSA升高，进一步检查确诊为前列腺恶性肿瘤，遂来院就诊。'
        comp = '患者主诉尿频、尿急、排尿困难，夜尿增多。偶有血尿。'
        tests = '直肠指诊触及前列腺硬结。PSA显著升高。前列腺穿刺活检病理确诊。'
        doc = '医生注意到患者前列腺质地坚硬，表面不规则。'
        treat = '建议患者根据分期行前列腺根治性切除术或放疗，辅以内分泌治疗。'
        disch = '出院时，患者排尿症状改善。建议患者定期复查PSA，按计划完成后续治疗。'
    elif '胰腺' in c:
        hist = '患者近数月出现上腹部隐痛，伴有皮肤巩膜黄染和体重下降，遂来院就诊。'
        comp = '患者主诉上腹部持续性疼痛，向背部放射，伴有食欲减退、皮肤巩膜黄染和体重下降。'
        tests = '腹部增强CT及MRI提示胰腺占位性病变，伴胆管扩张。CA19-9显著升高。'
        doc = '医生注意到患者皮肤巩膜黄染明显，上腹部深压痛。可触及肿大的胆囊。'
        treat = '建议患者根据肿瘤位置和分期行胰十二指肠切除术或姑息性治疗。'
        disch = '出院时，患者腹痛和黄疸有所改善。建议患者定期复查，注意营养支持。'
    elif '淋巴' in c:
        hist = '患者发现淋巴结肿大，伴有发热和体重下降，遂来院就诊。'
        comp = '患者主诉颈部或纵隔淋巴结无痛性进行性肿大，伴有发热、盗汗和体重下降。'
        tests = '淋巴结活检病理确诊为淋巴瘤。全身PET-CT评估分期。骨髓穿刺评估骨髓浸润。'
        doc = '医生注意到患者多处浅表淋巴结肿大，质地韧，活动度差。'
        treat = '建议患者根据病理类型和分期行化疗，必要时辅以放疗或造血干细胞移植。'
        disch = '出院时，患者淋巴结缩小，症状缓解。建议患者按周期完成化疗，定期复查。'
    elif '颅骨' in c or '骨巨' in c or '脑膜' in c:
        hist = '患者因头痛或头部包块就诊，影像学检查发现颅骨或颅内占位性病变。'
        comp = '患者主诉头痛，偶有恶心呕吐。头部可触及局部隆起。'
        tests = '头颅CT及MRI提示颅骨或脑膜占位性病变。活检或术后病理确诊。'
        doc = '医生注意到患者头部局部隆起，有轻压痛。神经系统检查未见明显异常。'
        treat = '建议患者行手术切除，根据病理类型决定是否辅以放疗。'
        disch = '出院时，患者头痛缓解，伤口愈合良好。建议患者定期复查头颅影像学。'
    elif '脾' in c:
        hist = '患者体检或影像学检查发现脾区占位性病变，遂来院就诊。'
        comp = '患者主诉左上腹隐痛，无明显其他不适。'
        tests = '腹部超声及CT提示脾区占位性病变。活检病理提示管状腺瘤。'
        doc = '医生注意到患者左上腹轻压痛，脾区叩击痛阳性。'
        treat = '建议患者行脾切除术，根据病理结果决定后续治疗方案。'
        disch = '出院时，患者恢复良好。建议患者定期复查腹部影像学，注意预防感染。'
    elif '扁桃体' in c or '淋巴结内' in c:
        hist = '患者出现咽部不适或颈部包块，遂来院就诊。'
        comp = '患者主诉咽部异物感，偶有吞咽不适。颈部可触及肿大淋巴结。'
        tests = '咽喉部检查见扁桃体肿大或溃疡。活检病理确诊为癌。'
        doc = '医生注意到患者咽部病变，颈部淋巴结肿大。'
        treat = '建议患者根据分期行手术切除或放化疗。'
        disch = '出院时，患者咽部症状缓解。建议患者定期复查，按计划完成后续治疗。'
    elif '继发' in c or '转移' in c:
        site = '背部' if '背' in c else ('盆腔' if '盆腔' in c else '躯干')
        hist = f'患者有原发恶性肿瘤病史，近期发现{site}转移灶，遂来院就诊。'
        comp = f'患者主诉{site}疼痛或发现包块，伴有全身乏力。'
        tests = f'影像学检查（CT/MRI/PET-CT）提示{site}转移性病变。活检病理证实为转移性肿瘤。'
        doc = f'医生注意到患者{site}可触及包块或压痛，一般情况欠佳。'
        treat = '建议患者根据原发肿瘤类型行全身化疗或靶向治疗，局部可行放疗。'
        disch = '出院时，患者疼痛有所缓解。建议患者定期复查，按计划完成全身治疗。'
    elif '标记物' in c or 'CA125' in c or 'TPSA' in c:
        hist = '患者体检发现肿瘤标志物升高，遂来院进一步排查。'
        comp = '患者无明显不适主诉，部分患者报告轻度乏力。'
        tests = '血清肿瘤标志物检测显示CA125和/或TPSA升高。影像学检查排查有无占位性病变。'
        doc = '医生注意到患者一般情况良好，体格检查未见明显异常。'
        treat = '建议患者定期复查肿瘤标志物，必要时行进一步专科检查。'
        disch = '出院时，患者一般情况稳定。建议患者定期随访，密切关注肿瘤标志物变化。'
    else:
        hist = '患者因发现体表或影像学占位性病变就诊，经进一步检查确诊为恶性肿瘤。'
        comp = '患者主诉病变部位疼痛或不适，伴有全身乏力、食欲减退和体重下降。'
        tests = '影像学检查（CT/MRI）提示占位性病变，活检病理确诊。全身评估有无转移。'
        doc = '医生注意到患者病变部位可触及肿块，质地较硬，边界欠清。'
        treat = '建议患者根据肿瘤分期行手术切除，术后辅以化疗或放疗。'
        disch = '出院时，患者病情稳定。建议患者按计划完成后续治疗，定期复查。'
    return fmt(hist, comp, tests, all_diag, text, doc, treat, disch, age, gender, eth)


def gen_card(text, nr, diags):
    age, gender, eth = demo()
    primary = diags[0] if diags else text
    all_diag = '、'.join(diags) if len(diags) > 1 else primary
    c = text + ' ' + nr
    if '心梗' in c or '心绞痛' in c or '冠心病' in c:
        hist = '患者有冠心病史，近期胸痛发作频繁且程度加重，遂来院就诊。'
        comp = '患者主诉胸骨后压榨性疼痛，向左肩及左臂放射，持续数分钟至十余分钟，伴出汗和胸闷。'
        tests = '心电图提示ST段改变或病理性Q波。心肌损伤标志物（肌钙蛋白）升高。冠状动脉造影显示冠状动脉狭窄。'
        doc = '医生注意到患者面色苍白，出冷汗。听诊心音低钝，未闻及明显杂音。'
        treat = '建议患者行经皮冠状动脉介入治疗（PCI），术后予以双联抗血小板及他汀类药物治疗。'
        disch = '出院时，患者胸痛消失，心功能稳定。建议患者规律服药，定期复查心脏彩超及心电图。'
    elif '心功能' in c or '心功' in c or '心功能不全' in c:
        hist = '患者有心脏病史，近期出现活动后气促和双下肢水肿加重，遂来院就诊。'
        comp = '患者主诉活动耐力下降，轻度活动即感气促，夜间不能平卧，双下肢凹陷性水肿。'
        tests = '心脏彩超提示射血分数下降，心腔扩大。BNP/NT-proBNP显著升高。胸部X线提示肺淤血。'
        doc = '医生注意到患者呼吸急促，双肺底可闻及湿啰音。心率增快，双下肢凹陷性水肿。'
        treat = '建议患者予以利尿剂、ACEI/ARB和β受体阻滞剂等药物规范治疗，限制钠盐摄入。'
        disch = '出院时，患者气促和水肿明显改善。建议患者规律服药，每日监测体重，限制活动量。'
    elif '冠脉' in c or '冠状动脉' in c:
        hist = '患者因胸闷不适就诊，冠状动脉造影发现冠状动脉扩张，遂来院进一步评估。'
        comp = '患者主诉活动后胸闷，偶有心悸。无明显胸痛。'
        tests = '冠状动脉造影提示冠状动脉扩张。心脏彩超评估心功能。心电图监测有无心律失常。'
        doc = '医生注意到患者心率正常，听诊未闻及明显杂音。'
        treat = '建议患者予以抗血小板及他汀类药物治疗，定期随访冠状动脉影像学。'
        disch = '出院时，患者胸闷症状缓解。建议患者规律服药，定期复查。'
    elif '高血压' in c:
        hist = '患者有高血压病史多年，血压控制欠佳，遂来院调整治疗方案。'
        comp = '患者主诉头晕、头痛，偶有眼花和耳鸣。测血压明显升高。'
        tests = '动态血压监测显示血压升高。心电图评估有无左心室肥厚。尿常规及肾功能检查评估靶器官损害。'
        doc = '医生注意到患者血压升高，心率正常。未闻及血管杂音。'
        treat = '建议患者调整降压药物方案，规律监测血压，控制钠盐摄入。'
        disch = '出院时，患者血压控制平稳。建议患者规律服药，定期监测血压。'
    elif '卵圆孔' in c:
        age = random.randint(1, 6)
        hist = '患儿因腹泻病就诊，常规心脏听诊发现杂音，进一步检查发现卵圆孔未闭。'
        comp = '患儿主诉腹泻，大便次数增多，为稀水样便。心脏听诊可闻及柔和收缩期杂音。'
        tests = '心脏彩超提示卵圆孔未闭，分流较小。大便常规提示轻度异常。'
        doc = '医生注意到患儿一般情况尚可，轻度脱水征象。心脏听诊有柔和杂音。'
        treat = '建议患儿补充液体和电解质纠正脱水。卵圆孔未闭暂不需特殊处理，定期随访。'
        disch = '出院时，患儿腹泻好转，脱水纠正。建议家长注意喂养卫生，定期复查心脏彩超。'
    else:
        hist = '患者因心脏相关症状就诊，经检查确诊为心脏疾病。'
        comp = '患者主诉胸闷、心悸，活动后加重。'
        tests = '心电图及心脏彩超提示心脏功能异常。'
        doc = '医生注意到患者心率异常，听诊有杂音。'
        treat = '建议患者予以药物治疗，定期随访心功能。'
        disch = '出院时，患者症状改善。建议患者规律服药，定期复查。'
    return fmt(hist, comp, tests, all_diag, text, doc, treat, disch, age, gender, eth)


def gen_neuro(text, nr, diags):
    age, gender, eth = demo()
    primary = diags[0] if diags else text
    all_diag = '、'.join(diags) if len(diags) > 1 else primary
    c = text + ' ' + nr
    if '吉兰' in c or '布氏' in c:
        hist = '患者数周前有发热史，此后出现进行性四肢无力，遂来院就诊。'
        comp = '患者主诉双下肢无力，逐渐累及上肢，伴有四肢末端感觉异常。腱反射减弱或消失。'
        tests = '脑脊液检查显示蛋白-细胞分离。肌电图提示神经传导速度减慢。'
        doc = '医生注意到患者四肢肌力下降，腱反射消失。感觉检查呈手套袜子样减退。'
        treat = '建议患者行静脉注射免疫球蛋白（IVIG）或血浆置换治疗，辅以营养神经药物。'
        disch = '出院时，患者肌力有所恢复。建议患者继续康复训练，定期复查肌电图。'
    elif '脱髓鞘' in c or '脑室' in c or '脑病' in c:
        hist = '患者近期出现认知功能下降和肢体无力，影像学检查发现脑部异常，遂来院就诊。'
        comp = '患者主诉记忆力减退，反应迟钝，伴有肢体无力和步态不稳。'
        tests = '头颅MRI提示脑室旁白质脱髓鞘改变或缺血性病变。脑电图显示异常脑电活动。'
        doc = '医生注意到患者神经系统检查示肌力下降，病理征阳性。认知功能评估下降。'
        treat = '建议患者予以改善脑循环和营养神经药物治疗，针对病因进行相应治疗。'
        disch = '出院时，患者症状有所改善。建议患者规律服药，定期复查头颅MRI。'
    elif '吞咽' in c:
        hist = '患者因脑病导致吞咽功能严重受损，遂来院就诊。'
        comp = '患者主诉吞咽困难，饮水呛咳，进食量明显减少。伴有言语不清。'
        tests = '洼田饮水试验评估吞咽功能。头颅CT/MRI提示脑部病变。'
        doc = '医生注意到患者吞咽反射减弱，口腔内有残留食物。营养状况欠佳。'
        treat = '建议患者留置胃管保证营养摄入，进行吞咽功能康复训练，针对脑病进行治疗。'
        disch = '出院时，患者吞咽功能略有改善。建议患者继续康复训练，注意营养支持。'
    elif '坐骨神经' in c or '周围神经' in c or '多发性神经' in c:
        hist = '患者出现肢体麻木和疼痛，逐渐加重，遂来院就诊。'
        comp = '患者主诉下肢放射性疼痛和麻木，行走时加重。四肢末端感觉减退。'
        tests = '肌电图及神经传导速度检查提示周围神经损害。'
        doc = '医生注意到患者四肢末端感觉减退，腱反射减弱。直腿抬高试验可阳性。'
        treat = '建议患者予以营养神经药物（如B族维生素）和镇痛药物治疗，辅以物理治疗。'
        disch = '出院时，患者疼痛和麻木有所缓解。建议患者继续营养神经治疗，定期复查。'
    elif '脊髓' in c or '栓系' in c:
        hist = '患者自幼发现腰骶部皮肤异常，影像学检查提示脊髓病变，遂来院就诊。'
        comp = '患者主诉腰部疼痛，下肢感觉和运动功能减退，伴有大小便功能障碍。'
        tests = '脊柱MRI提示脊髓栓系或脊髓脂肪瘤。'
        doc = '医生注意到患者腰骶部皮肤可见异常（如凹陷、毛发），下肢肌力下降。'
        treat = '建议患者行脊髓栓系松解术或肿瘤切除术，术后辅以康复治疗。'
        disch = '出院时，患者症状有所改善。建议患者定期复查脊柱MRI，进行康复训练。'
    elif '静脉窦' in c:
        hist = '患者因头痛就诊，影像学检查发现脑静脉窦发育异常，遂来院进一步评估。'
        comp = '患者主诉反复头痛，偶有视物模糊。'
        tests = '头颅MRV提示脑静脉窦发育不全。头颅MRI排除其他病变。'
        doc = '医生注意到患者神经系统检查未见明显局灶性体征。'
        treat = '建议患者予以对症治疗，定期随访影像学。'
        disch = '出院时，患者头痛有所缓解。建议患者定期复查，注意观察症状变化。'
    elif '肢体无力' in c or '胸髓' in c:
        hist = '患者出现发作性双下肢无力，遂来院就诊排查病因。'
        comp = '患者主诉双下肢发作性无力，行走困难，偶有感觉异常。'
        tests = '胸椎MRI评估胸髓有无病变。肌电图及神经传导速度检查。'
        doc = '医生注意到患者下肢肌力下降，感觉检查可见感觉平面。'
        treat = '建议患者针对病因进行治疗，辅以营养神经药物和康复训练。'
        disch = '出院时，患者下肢无力有所改善。建议患者定期复查，继续康复训练。'
    elif '头痛' in c or '头晕' in c or '神经症' in c or '后循环' in c:
        hist = '患者反复出现头痛和头晕，影响日常生活，遂来院就诊。'
        comp = '患者主诉头痛呈搏动性或胀痛，伴有头晕、恶心。部分患者有焦虑和睡眠障碍。'
        tests = '头颅CT/MRI排除颅内占位。经颅多普勒超声评估脑血流。血压监测。'
        doc = '医生注意到患者神经系统检查未见明显局灶性体征。血压可偏高。'
        treat = '建议患者予以改善脑循环药物和镇痛药物治疗，调节生活方式，必要时心理疏导。'
        disch = '出院时，患者头痛和头晕有所缓解。建议患者规律作息，定期随访。'
    else:
        hist = '患者因神经系统症状就诊，经检查确诊为神经系统疾病。'
        comp = '患者主诉肢体无力、感觉异常或头痛头晕。'
        tests = '头颅CT/MRI及神经电生理检查提示神经系统异常。'
        doc = '医生注意到患者神经系统检查有异常体征。'
        treat = '建议患者针对病因进行治疗，辅以营养神经药物。'
        disch = '出院时，患者症状有所改善。建议患者定期复查，规律服药。'
    return fmt(hist, comp, tests, all_diag, text, doc, treat, disch, age, gender, eth)

def gen_gi(text, nr, diags):
    age, gender, eth = demo()
    primary = diags[0] if diags else text
    all_diag = '、'.join(diags) if len(diags) > 1 else primary
    c = text + ' ' + nr
    if '胃炎' in c or '糜烂' in c or '浅表' in c or '萎缩' in c or '肠化生' in c:
        hist = '患者反复出现上腹部不适，餐后饱胀，遂来院就诊。'
        comp = '患者主诉上腹部隐痛或胀痛，餐后加重，伴有嗳气、反酸和食欲减退。'
        tests = '胃镜检查提示胃黏膜充血、水肿或糜烂，活检病理提示慢性胃炎或萎缩性胃炎伴肠上皮化生。幽门螺杆菌检测可阳性。'
        doc = '医生注意到患者上腹部有轻压痛，无反跳痛。'
        treat = '建议患者予以抑酸药、胃黏膜保护剂治疗，幽门螺杆菌阳性者行根除治疗。'
        disch = '出院时，患者上腹部症状缓解。建议患者规律饮食，定期复查胃镜。'
    elif '肝' in c or '腹水' in c or '胸水' in c or '胸腔积液' in c:
        hist = '患者有慢性肝病史，近期出现腹胀和腹围增大，遂来院就诊。'
        comp = '患者主诉腹胀，腹围增大，伴有乏力、食欲减退和尿量减少。'
        tests = '腹部超声提示肝脏缩小、表面不平，伴有腹水和胸腔积液。肝功能异常。'
        doc = '医生注意到患者腹部膨隆，移动性浊音阳性。有肝掌和蜘蛛痣。'
        treat = '建议患者予以利尿剂消腹水，保肝治疗，限制水钠摄入。'
        disch = '出院时，患者腹胀减轻，腹水减少。建议患者规律服药，定期复查肝功能和腹部超声。'
    elif '肠易激' in c or '肠激惹' in c:
        hist = '患者长期反复出现腹痛和排便异常，影响生活质量，遂来院就诊。'
        comp = '患者主诉腹痛与排便相关，排便后腹痛缓解。大便次数和性状改变，交替出现腹泻和便秘。'
        tests = '结肠镜检查排除器质性病变。大便常规及隐血阴性。'
        doc = '医生注意到患者腹部无压痛，肠鸣音正常。'
        treat = '建议患者调节饮食结构，予以解痉药和益生菌治疗，必要时辅以心理疏导。'
        disch = '出院时，患者腹痛和排便异常有所改善。建议患者注意饮食调理，规律作息。'
    elif '胰腺' in c:
        hist = '患者因反复腹痛就诊，影像学检查发现胰腺异常，遂来院进一步评估。'
        comp = '患者主诉上腹部疼痛，向背部放射，伴有消化不良和脂肪泻。'
        tests = '腹部CT/MRI提示胰腺分裂症或其他胰腺异常。淀粉酶和脂肪酶检测。'
        doc = '医生注意到患者上腹部深压痛，无反跳痛。'
        treat = '建议患者予以胰酶替代治疗和镇痛药物，注意饮食调理。'
        disch = '出院时，患者腹痛缓解。建议患者低脂饮食，定期复查腹部影像学。'
    elif '消化道出血' in c or '胃窦' in c or '十二指肠' in c:
        hist = '患者突发呕血或黑便，伴有头晕和乏力，遂来院急诊。'
        comp = '患者主诉呕血和/或黑便，伴有头晕、心悸和出冷汗。'
        tests = '胃镜检查提示胃窦病变或出血灶。血常规提示贫血。'
        doc = '医生注意到患者面色苍白，心率增快，血压偏低。'
        treat = '建议患者行内镜下止血治疗，予以抑酸药和补液输血支持。'
        disch = '出院时，患者出血停止，贫血纠正。建议患者规律饮食，定期复查胃镜。'
    elif '结肠炎' in c or '嗜酸' in c:
        hist = '患者出现腹泻和腹痛，遂来院就诊。'
        comp = '患者主诉腹泻，大便带有黏液，伴有腹痛和腹胀。'
        tests = '结肠镜检查及活检提示嗜酸细胞性胃肠炎。大便常规及培养。'
        doc = '医生注意到患者腹部有轻压痛，肠鸣音活跃。'
        treat = '建议患者予以糖皮质激素和对症治疗，排查过敏原。'
        disch = '出院时，患者腹泻和腹痛缓解。建议患者注意饮食避免过敏原，定期复查。'
    elif '反流' in c:
        hist = '患者出现反酸和烧心，遂来院就诊。'
        comp = '患者主诉胸骨后烧灼感，反酸，餐后和夜间加重。'
        tests = '胃镜提示反流性食管炎。24小时食管pH监测。'
        doc = '医生注意到患者一般情况尚可。'
        treat = '建议患者予以质子泵抑制剂治疗，调整生活方式。'
        disch = '出院时，患者反酸和烧心缓解。建议患者规律服药，注意饮食和体位。'
    else:
        hist = '患者因消化系统症状就诊，经检查确诊为消化系统疾病。'
        comp = '患者主诉腹部不适，伴有消化不良。'
        tests = '胃镜/肠镜及腹部影像学检查提示消化道病变。'
        doc = '医生注意到患者腹部有压痛。'
        treat = '建议患者针对病因治疗，注意饮食调理。'
        disch = '出院时，患者症状改善。建议患者定期复查。'
    return fmt(hist, comp, tests, all_diag, text, doc, treat, disch, age, gender, eth)


def gen_gyn(text, nr, diags):
    age, gender, eth = demo()
    gender = '女性'
    primary = diags[0] if diags else text
    all_diag = '、'.join(diags) if len(diags) > 1 else primary
    c = text + ' ' + nr
    if 'CIN' in c or '上皮内' in c or '挖空' in c or '累及腺体' in c:
        hist = '患者体检发现宫颈细胞学异常，遂来院进一步检查。'
        comp = '患者主诉接触性阴道出血，阴道分泌物增多。部分患者无明显症状。'
        tests = '阴道镜检查及宫颈活检病理确诊。HPV检测可阳性。'
        doc = '医生注意到患者宫颈可见糜烂面或醋酸白上皮。'
        treat = '建议患者根据病变级别行宫颈LEEP刀或冷刀锥切术，术后定期随访。'
        disch = '出院时，患者阴道出血停止。建议患者定期复查宫颈细胞学和HPV。'
    elif '不孕' in c:
        hist = '患者婚后未避孕多年未孕，遂来院就诊排查原因。'
        comp = '患者主诉未能自然受孕，月经周期不规律。'
        tests = '妇科超声评估卵巢和子宫。性激素六项检查。输卵管造影评估通畅性。'
        doc = '医生注意到患者一般情况尚可，妇科检查未见明显异常。'
        treat = '建议患者针对不孕原因进行治疗，必要时辅助生殖技术。'
        disch = '出院时，患者明确不孕原因。建议患者规律监测排卵，定期随访。'
    elif '阴道' in c or '霉菌' in c:
        hist = '患者出现外阴瘙痒和白带异常，遂来院就诊。'
        comp = '患者主诉外阴瘙痒，白带增多呈豆渣样，伴有灼热感。'
        tests = '白带常规提示真菌性阴道炎。'
        doc = '医生注意到患者外阴充血，阴道内有豆渣样分泌物。'
        treat = '建议患者予以抗真菌药物治疗，注意个人卫生。'
        disch = '出院时，患者症状缓解。建议患者注意卫生，定期复查。'
    elif '外阴' in c:
        hist = '患者发现外阴皮肤病变，遂来院就诊。'
        comp = '患者主诉外阴瘙痒，局部皮肤颜色改变或有斑块。'
        tests = '外阴活检病理确诊为外阴上皮内瘤样变。'
        doc = '医生注意到患者外阴局部皮肤有色素改变或斑块。'
        treat = '建议患者根据病变范围行局部切除或药物治疗。'
        disch = '出院时，患者症状缓解。建议患者定期复查外阴病变。'
    else:
        hist = '患者因妇科症状就诊，经检查确诊为妇科疾病。'
        comp = '患者主诉下腹部不适或月经异常。'
        tests = '妇科检查及超声提示妇科病变。'
        doc = '医生注意到患者妇科检查有异常发现。'
        treat = '建议患者针对病因治疗。'
        disch = '出院时，患者症状改善。建议患者定期复查。'
    return fmt(hist, comp, tests, all_diag, text, doc, treat, disch, age, gender, eth)


def gen_uro(text, nr, diags):
    age, gender, eth = demo()
    primary = diags[0] if diags else text
    all_diag = '、'.join(diags) if len(diags) > 1 else primary
    c = text + ' ' + nr
    if '结石' in c:
        hist = '患者突发腰部绞痛，伴有恶心呕吐，遂来院急诊。'
        comp = '患者主诉腰部或腹部突发剧烈绞痛，向会阴部放射，伴有恶心呕吐和血尿。'
        tests = '泌尿系CT提示输尿管结石，伴有肾积水。尿常规提示血尿。'
        doc = '医生注意到患者肾区叩击痛阳性，腹部有压痛。'
        treat = '建议患者行体外冲击波碎石或输尿管镜碎石取石术，辅以镇痛和解痉药物。'
        disch = '出院时，患者疼痛缓解，结石排出或取出。建议患者多饮水，定期复查。'
    elif '前列腺' in c:
        hist = '患者因前列腺疾病行手术治疗，现来院复查。'
        comp = '患者主诉术后排尿情况改善，偶有尿频和尿急。'
        tests = '尿常规评估有无感染。PSA检测。泌尿系超声评估前列腺情况。'
        doc = '医生注意到患者术后恢复良好，排尿通畅。'
        treat = '建议患者继续定期随访，注意预防感染。'
        disch = '出院时，患者情况稳定。建议患者定期复查PSA和超声。'
    else:
        hist = '患者因泌尿系统症状就诊，经检查确诊为泌尿系统疾病。'
        comp = '患者主诉尿频、尿急或腰痛。'
        tests = '尿常规及泌尿系超声提示异常。'
        doc = '医生注意到患者肾区有叩击痛。'
        treat = '建议患者针对病因治疗。'
        disch = '出院时，患者症状改善。建议患者定期复查。'
    return fmt(hist, comp, tests, all_diag, text, doc, treat, disch, age, gender, eth)


def gen_endo(text, nr, diags):
    age, gender, eth = demo()
    primary = diags[0] if diags else text
    all_diag = '、'.join(diags) if len(diags) > 1 else primary
    c = text + ' ' + nr
    if '糖尿病' in c or '低血糖' in c:
        hist = '患者有糖尿病史，近期血糖波动较大，反复出现低血糖发作，遂来院就诊。'
        comp = '患者主诉反复出现心慌、出汗、手抖和饥饿感，测血糖偏低。伴有骨质疏松和高血压。'
        tests = '糖化血红蛋白（HbA1c）评估血糖控制情况。空腹及餐后血糖监测。骨密度检测提示骨质疏松。'
        doc = '医生注意到患者一般情况尚可，调整降糖方案后低血糖发作减少。'
        treat = '建议患者调整降糖药物方案，加强血糖监测，补充钙剂和维生素D治疗骨质疏松。'
        disch = '出院时，患者血糖控制平稳，低血糖发作减少。建议患者规律监测血糖，定期复查。'
    elif '甲状旁腺' in c:
        hist = '患者因手足麻木和抽搐就诊，检查发现甲状旁腺功能减退，遂来院治疗。'
        comp = '患者主诉手足麻木、刺痛和抽搐，Chvostek征和Trousseau征阳性。'
        tests = '血钙降低，血磷升高。甲状旁腺激素（PTH）降低。'
        doc = '医生注意到患者手足搐搦，面部肌肉痉挛。'
        treat = '建议患者补充钙剂和维生素D，定期监测血钙和血磷。'
        disch = '出院时，患者手足麻木和抽搐缓解。建议患者规律服药，定期复查血钙。'
    elif '甲状腺' in c:
        hist = '患者发现颈部肿物，遂来院就诊。'
        comp = '患者主诉颈部肿块，吞咽时有异物感。'
        tests = '甲状腺超声提示结节或肿物。甲状腺功能检查。'
        doc = '医生注意到患者甲状腺可触及结节，随吞咽上下移动。'
        treat = '建议患者根据结节性质行手术切除或随访观察。'
        disch = '出院时，患者恢复良好。建议患者定期复查甲状腺功能和超声。'
    elif '尿酸' in c:
        hist = '患者因关节疼痛和尿酸升高就诊，遂来院治疗。'
        comp = '患者主诉关节疼痛，以第一跖趾关节为著，伴有大便不调。'
        tests = '血尿酸升高。关节超声评估有无痛风石。'
        doc = '医生注意到患者关节红肿热痛。'
        treat = '建议患者予以降尿酸药物治疗，控制饮食，多饮水。'
        disch = '出院时，患者关节疼痛缓解，尿酸下降。建议患者低嘌呤饮食，定期复查。'
    else:
        hist = '患者因内分泌相关症状就诊，经检查确诊为内分泌疾病。'
        comp = '患者主诉代谢异常相关症状。'
        tests = '相关内分泌激素检测异常。'
        doc = '医生注意到患者有内分泌异常体征。'
        treat = '建议患者针对病因进行内分泌治疗。'
        disch = '出院时，患者症状改善。建议患者规律服药，定期复查。'
    return fmt(hist, comp, tests, all_diag, text, doc, treat, disch, age, gender, eth)


def gen_hem(text, nr, diags):
    age, gender, eth = demo()
    primary = diags[0] if diags else text
    all_diag = '、'.join(diags) if len(diags) > 1 else primary
    c = text + ' ' + nr
    if '贫血' in c:
        hist = '患者出现面色苍白和乏力，检查发现贫血，遂来院就诊。'
        comp = '患者主诉乏力、头晕、面色苍白，活动后心悸气促。伴有发热。'
        tests = '血常规提示血红蛋白降低。网织红细胞计数。铁代谢指标检测。'
        doc = '医生注意到患者面色苍白，心率增快。'
        treat = '建议患者针对贫血原因治疗，补充铁剂或叶酸/维生素B12，必要时输血。'
        disch = '出院时，患者血红蛋白有所回升。建议患者规律服药，定期复查血常规。'
    elif '粒细胞' in c or '白细胞' in c:
        hist = '患者体检发现白细胞减少，遂来院就诊。'
        comp = '患者主诉乏力，易感冒。部分患者无明显症状。'
        tests = '血常规提示白细胞或中性粒细胞减少。骨髓穿刺评估造血功能。'
        doc = '医生注意到患者一般情况尚可，未见感染征象。'
        treat = '建议患者予以升白细胞药物治疗，注意预防感染。'
        disch = '出院时，患者白细胞有所回升。建议患者定期复查血常规，注意防护。'
    elif '移植' in c or '造血' in c:
        hist = '患者有血液系统肿瘤病史，行自体造血干细胞移植后，现来院复查。'
        comp = '患者主诉一般情况可，偶有乏力和低热。'
        tests = '血常规评估造血重建情况。骨髓穿刺评估有无复发。影像学检查评估有无残留病灶。'
        doc = '医生注意到患者移植后恢复良好，血象基本正常。'
        treat = '建议患者继续定期随访，注意预防感染和移植物抗宿主病。'
        disch = '出院时，患者病情稳定。建议患者定期复查血常规和骨髓。'
    elif '再生障碍' in c or '红细胞' in c:
        hist = '患者出现贫血和乏力，检查发现纯红细胞再生障碍，遂来院就诊。'
        comp = '患者主诉面色苍白、乏力和心悸，呈进行性加重。'
        tests = '血常规提示正细胞正色素性贫血，网织红细胞显著降低。骨髓穿刺提示红系增生极度低下。'
        doc = '医生注意到患者面色苍白，心率增快。'
        treat = '建议患者予以免疫抑制剂治疗，必要时输血支持，定期复查血常规。'
        disch = '出院时，患者贫血有所改善。建议患者规律服药，定期复查。'
    else:
        hist = '患者因血液系统异常就诊，经检查确诊为血液系统疾病。'
        comp = '患者主诉乏力、面色苍白或易感染。'
        tests = '血常规及骨髓检查提示血液系统异常。'
        doc = '医生注意到患者有贫血或感染征象。'
        treat = '建议患者针对病因治疗。'
        disch = '出院时，患者症状改善。建议患者定期复查血常规。'
    return fmt(hist, comp, tests, all_diag, text, doc, treat, disch, age, gender, eth)

def gen_ortho(text, nr, diags):
    age, gender, eth = demo()
    primary = diags[0] if diags else text
    all_diag = '、'.join(diags) if len(diags) > 1 else primary
    c = text + ' ' + nr
    if '骨折' in c:
        if '术后' in c or '后' in c:
            hist = '患者因骨折行手术治疗，现来院复查恢复情况。'
            comp = '患者主诉术后患肢疼痛减轻，活动范围逐渐恢复。'
            tests = 'X线复查提示骨折对位对线良好，内固定位置正常。'
            doc = '医生注意到患者手术切口愈合良好，患肢无明显畸形。'
            treat = '建议患者逐步进行功能锻炼，定期复查X线评估骨折愈合。'
            disch = '出院时，患者恢复良好。建议患者继续康复训练，定期随访。'
        else:
            hist = '患者因外伤导致骨折，遂来院就诊。'
            comp = '患者主诉受伤部位疼痛、肿胀和活动障碍。'
            tests = 'X线及CT检查提示骨折，评估骨折类型和移位情况。'
            doc = '医生注意到患者患肢肿胀、压痛和畸形，活动受限。'
            treat = '建议患者根据骨折情况行手法复位石膏固定或切开复位内固定术。'
            disch = '出院时，患者疼痛减轻，骨折固定良好。建议患者定期复查X线，进行功能锻炼。'
    elif '椎间盘' in c:
        hist = '患者长期腰痛，近期加重并向下肢放射，遂来院就诊。'
        comp = '患者主诉腰部疼痛，向一侧或双侧下肢放射，伴有麻木和行走困难。'
        tests = '腰椎MRI提示椎间盘突出，压迫神经根。'
        doc = '医生注意到患者直腿抬高试验阳性，下肢感觉和肌力减退。'
        treat = '建议患者先行保守治疗（卧床休息、牵引、药物），必要时行椎间盘切除术。'
        disch = '出院时，患者腰痛和下肢放射痛缓解。建议患者注意腰部保护，定期复查。'
    elif '半月板' in c:
        hist = '患者膝关节外伤后出现疼痛和弹响，遂来院就诊。'
        comp = '患者主诉膝关节疼痛，活动时有弹响和交锁现象，行走不稳。'
        tests = '膝关节MRI提示盘状半月板伴撕裂。'
        doc = '医生注意到患者膝关节肿胀，McMurray试验阳性。'
        treat = '建议患者行关节镜下半月板修整或切除术，术后辅以康复训练。'
        disch = '出院时，患者膝关节疼痛缓解。建议患者逐步进行功能锻炼，定期复查。'
    elif '退变' in c or '退行性' in c or 'OA' in c or '骨关节病' in c:
        side = '左膝' if '左膝' in c else ('右膝' if '右膝' in c else '关节')
        hist = f'患者{side}反复疼痛伴活动受限，症状在近半年内逐渐加重。'
        comp = f'患者主诉{side}疼痛，尤其在上下楼梯和负重时明显，伴有关节弹响。'
        tests = f'X线影像显示{side}关节间隙变窄，关节边缘骨质增生，关节腔内可见游离体影。'
        doc = f'医生注意到{side}关节活动范围受限，屈伸时伴有弹响。关节肿胀，局部压痛。'
        treat = f'建议患者行关节镜清理术取出游离体，辅以NSAIDs药物控制疼痛。'
        disch = f'出院时，患者{side}疼痛明显缓解，活动范围改善。建议患者术后逐步康复训练。'
    elif '髋' in c:
        hist = '患者自幼发现髋关节异常，近期症状加重，遂来院就诊。'
        comp = '患者主诉髋关节疼痛和活动受限，行走时跛行。'
        tests = '骨盆X线提示髋关节半脱位或退行性改变。'
        doc = '医生注意到患者步态异常，髋关节活动范围受限。'
        treat = '建议患者根据病情行保守治疗或手术矫正。'
        disch = '出院时，患者症状有所改善。建议患者定期复查，进行康复训练。'
    elif '骨坏死' in c or '死骨' in c:
        hist = '患者因髋部疼痛就诊，影像学及病理检查发现骨坏死，遂来院治疗。'
        comp = '患者主诉髋部或受累部位疼痛，活动时加重，伴活动受限。'
        tests = 'X线及MRI提示骨质坏死改变。病理检查送检组织为死骨纤维组织伴坏死。'
        doc = '医生注意到患者受累部位压痛，活动范围受限。'
        treat = '建议患者根据坏死范围行保守治疗或手术清除死骨。'
        disch = '出院时，患者疼痛有所缓解。建议患者避免负重，定期复查。'
    elif '髓核' in c or '钙盐' in c:
        hist = '患者因腰痛就诊，影像学检查发现椎间盘退变伴钙化，遂来院治疗。'
        comp = '患者主诉腰部疼痛，偶有下肢放射痛。'
        tests = '腰椎MRI及CT提示髓核组织伴坏死及钙盐沉积。'
        doc = '医生注意到患者腰部压痛，活动受限。'
        treat = '建议患者予以保守治疗，必要时行手术治疗。'
        disch = '出院时，患者腰痛缓解。建议患者注意腰部保护，定期复查。'
    elif '隐裂' in c or '弓峡' in c or '骶' in c:
        hist = '患者因腰部不适就诊，影像学检查发现椎弓峡裂或隐裂，遂来院评估。'
        comp = '患者主诉腰部隐痛，久坐或久站后加重。'
        tests = '腰椎X线及CT提示椎弓峡裂或骶椎隐裂。'
        doc = '医生注意到患者腰部活动度正常，局部轻压痛。'
        treat = '建议患者保守治疗，加强腰背肌锻炼，定期随访。'
        disch = '出院时，患者腰部症状缓解。建议患者注意腰部保护，定期复查。'
    elif '挛缩' in c:
        hist = '患者因外伤后关节活动受限就诊，诊断为关节挛缩，遂来院治疗。'
        comp = '患者主诉关节僵硬和活动范围受限，伴有疼痛和肌肉萎缩。'
        tests = 'X线排除骨折。肌电图评估肌肉和神经功能。'
        doc = '医生注意到患者关节活动范围明显受限，可见废用性肌肉萎缩。'
        treat = '建议患者进行物理治疗改善活动范围，辅以NSAIDs药物疼痛管理。'
        disch = '出院时，患者关节挛缩有所改善。建议患者在家中继续锻炼，定期复诊。'
    elif '撕脱' in c:
        hist = '患者因外伤导致肌腱止点撕脱性骨折，遂来院就诊。'
        comp = '患者主诉肘部疼痛、肿胀和活动受限。'
        tests = 'X线及CT提示肌腱止点撕脱性骨折。'
        doc = '医生注意到患者肘关节肿胀、压痛，屈伸活动受限。'
        treat = '建议患者根据骨折移位情况行保守治疗或切开复位内固定术。'
        disch = '出院时，患者疼痛减轻，骨折固定良好。建议患者定期复查，进行功能锻炼。'
    else:
        hist = '患者因骨科相关症状就诊，经检查确诊为骨科疾病。'
        comp = '患者主诉关节或骨骼疼痛，活动受限。'
        tests = 'X线及MRI检查提示骨科异常。'
        doc = '医生注意到患者局部有压痛和活动受限。'
        treat = '建议患者针对病因治疗，辅以康复训练。'
        disch = '出院时，患者症状改善。建议患者定期复查，继续康复。'
    return fmt(hist, comp, tests, all_diag, text, doc, treat, disch, age, gender, eth)


def gen_resp(text, nr, diags):
    age, gender, eth = demo()
    primary = diags[0] if diags else text
    all_diag = '、'.join(diags) if len(diags) > 1 else primary
    c = text + ' ' + nr
    if '血气胸' in c or '积血' in c or '积气' in c:
        side = '右侧' if '右' in c else '左侧'
        hist = f'患者因外伤后出现{side}胸痛和呼吸困难，遂来院急诊。'
        comp = f'患者主诉{side}胸痛，呼吸时加重，伴有胸闷和气促。'
        tests = f'胸部X线及CT提示{side}胸腔积血并积气。'
        doc = f'医生注意到患者呼吸急促，{side}肺呼吸音减弱。'
        treat = '建议患者行胸腔闭式引流术排出积血和积气，辅以抗感染和对症治疗。'
        disch = '出院时，患者呼吸困难缓解，胸腔积血积气吸收。建议患者定期复查胸部影像学。'
    else:
        hist = '患者因呼吸系统症状就诊，经检查确诊为呼吸系统疾病。'
        comp = '患者主诉咳嗽、咳痰或呼吸困难。'
        tests = '胸部影像学检查提示异常。'
        doc = '医生注意到患者呼吸音异常。'
        treat = '建议患者针对病因治疗。'
        disch = '出院时，患者症状改善。建议患者定期复查。'
    return fmt(hist, comp, tests, all_diag, text, doc, treat, disch, age, gender, eth)


def gen_ent(text, nr, diags):
    age, gender, eth = demo()
    primary = diags[0] if diags else text
    all_diag = '、'.join(diags) if len(diags) > 1 else primary
    c = text + ' ' + nr
    if '喉' in c or '气管切开' in c:
        hist = '患者因喉部疾病行喉部分切除及气管切开术，现来院复查。'
        comp = '患者主诉术后呼吸通畅，发音功能改变。'
        tests = '喉镜检查评估术后恢复情况。'
        doc = '医生注意到患者气管切开处愈合良好。'
        treat = '建议患者定期随访，进行发音康复训练。'
        disch = '出院时，患者恢复良好。建议患者定期复查喉镜。'
    elif '舌' in c:
        hist = '患者发现舌部异常，遂来院就诊。'
        comp = '患者主诉舌部不适，舌面可见沟纹。'
        tests = '口腔检查提示沟纹舌。'
        doc = '医生注意到患者舌背可见深浅不一的沟纹。'
        treat = '建议患者注意口腔卫生，对症治疗。'
        disch = '出院时，患者症状缓解。建议患者保持口腔清洁，定期复查。'
    elif '内耳' in c or '迷路' in c:
        hist = '患者出现眩晕和听力下降，遂来院就诊。'
        comp = '患者主诉反复发作性眩晕，伴有耳鸣和听力下降。'
        tests = '纯音测听及前庭功能检查提示内耳异常。MRI排除其他病变。'
        doc = '医生注意到患者有眼震，Romberg征阳性。'
        treat = '建议患者予以利尿剂和前庭抑制剂治疗，低盐饮食。'
        disch = '出院时，患者眩晕症状缓解。建议患者定期复查听力。'
    else:
        hist = '患者因耳鼻喉相关症状就诊，经检查确诊。'
        comp = '患者主诉咽部或耳部不适。'
        tests = '专科检查提示异常。'
        doc = '医生注意到患者有局部体征。'
        treat = '建议患者针对病因治疗。'
        disch = '出院时，患者症状改善。建议患者定期复查。'
    return fmt(hist, comp, tests, all_diag, text, doc, treat, disch, age, gender, eth)


def gen_eye(text, nr, diags):
    age, gender, eth = demo()
    primary = diags[0] if diags else text
    all_diag = '、'.join(diags) if len(diags) > 1 else primary
    c = text + ' ' + nr
    if '散粒肿' in c or '霰粒肿' in c or '睑板腺' in c:
        hist = '患者发现眼睑包块，遂来院就诊。'
        comp = '患者主诉左眼眼睑无痛性包块，逐渐增大。'
        tests = '眼部检查提示睑板腺囊肿。眼压测量提示双眼高眼压。'
        doc = '医生注意到患者左眼眼睑可触及囊性包块，无红肿压痛。'
        treat = '建议患者行霰粒肿刮除术，高眼压者定期监测眼压。'
        disch = '出院时，患者眼睑包块消除。建议患者定期复查眼压。'
    elif '眼压' in c:
        hist = '患者体检发现眼压升高，遂来院进一步评估。'
        comp = '患者主诉偶有眼胀，无明显视力下降。'
        tests = '眼压测量提示双眼高眼压。眼底检查及视野检查评估视神经损害。'
        doc = '医生注意到患者前房深度正常，眼底视盘未见明显异常。'
        treat = '建议患者定期监测眼压，必要时予以降眼压药物。'
        disch = '出院时，患者眼压稳定。建议患者定期复查眼压和视野。'
    else:
        hist = '患者因眼部症状就诊，经检查确诊。'
        comp = '患者主诉视力下降或眼部不适。'
        tests = '眼部检查提示异常。'
        doc = '医生注意到患者有眼部体征。'
        treat = '建议患者针对病因治疗。'
        disch = '出院时，患者症状改善。建议患者定期复查。'
    return fmt(hist, comp, tests, all_diag, text, doc, treat, disch, age, gender, eth)


def gen_derm(text, nr, diags):
    age, gender, eth = demo()
    primary = diags[0] if diags else text
    all_diag = '、'.join(diags) if len(diags) > 1 else primary
    c = text + ' ' + nr
    if '褥疮' in c or '压疮' in c:
        hist = '患者长期卧床，出现多处皮肤压疮，遂来院就诊。'
        comp = '患者主诉骶髂部和双下肢皮肤破溃，伴有疼痛。'
        tests = '伤口评估压疮分期。血常规评估有无感染。'
        doc = '医生注意到患者双侧髂前上棘和双下肢多处压疮，部分深达肌层。'
        treat = '建议患者定期换药，使用减压床垫，加强营养支持，必要时清创。'
        disch = '出院时，患者压疮有所愈合。建议家属定时翻身，保持皮肤清洁干燥。'
    elif '擦伤' in c or '挫伤' in c or '软组织' in c:
        hist = '患者因外伤导致皮肤损伤，遂来院就诊。'
        comp = '患者主诉受伤部位疼痛，皮肤表面擦伤或挫伤。'
        tests = 'X线排除骨折。伤口评估损伤范围。'
        doc = '医生注意到患者受伤部位皮肤擦伤，局部肿胀和压痛。'
        treat = '建议患者清创消毒，包扎伤口，预防感染。'
        disch = '出院时，患者伤口愈合良好。建议患者保持伤口清洁，定期换药。'
    elif '疖肿' in c:
        hist = '患者发现腋窝肿块，伴有红肿疼痛，遂来院就诊。'
        comp = '患者主诉腋窝红肿热痛，可触及硬结。'
        tests = '血常规提示白细胞升高。'
        doc = '医生注意到患者腋窝皮肤红肿，可触及有波动的疖肿。'
        treat = '建议患者行切开引流术，辅以抗生素治疗。'
        disch = '出院时，患者红肿消退，引流通畅。建议患者注意卫生，定期换药。'
    elif '囊肿' in c:
        hist = '患者发现腰背部包块，遂来院就诊。'
        comp = '患者主诉腰背部皮下包块，无痛性增大。'
        tests = '超声检查提示皮下囊肿。'
        doc = '医生注意到患者腰背部可触及囊性包块，边界清楚。'
        treat = '建议患者行囊肿切除术。'
        disch = '出院时，患者伤口愈合良好。建议患者定期复查。'
    elif '皮肤缺损' in c:
        hist = '新生儿出生后发现皮肤缺损，遂来院就诊。'
        comp = '患儿出生后即见皮肤缺损区域。'
        tests = '体格检查评估皮肤缺损范围。'
        doc = '医生注意到患儿皮肤缺损区域，基底红润。'
        treat = '建议患儿加强创面护理，预防感染，促进上皮化。'
        disch = '出院时，患儿皮肤缺损逐渐愈合。建议家长注意创面护理，定期复查。'
    else:
        hist = '患者因皮肤病变就诊，经检查确诊。'
        comp = '患者主诉皮肤不适或发现皮损。'
        tests = '皮肤检查及活检提示异常。'
        doc = '医生注意到患者有皮肤病变。'
        treat = '建议患者针对病因治疗。'
        disch = '出院时，患者皮损改善。建议患者定期复查。'
    return fmt(hist, comp, tests, all_diag, text, doc, treat, disch, age, gender, eth)


def gen_rheum(text, nr, diags):
    age, gender, eth = demo()
    primary = diags[0] if diags else text
    all_diag = '、'.join(diags) if len(diags) > 1 else primary
    c = text + ' ' + nr
    if '关节炎' in c:
        hist = '患者出现关节红肿疼痛，遂来院就诊。'
        comp = '患者主诉多个关节疼痛、肿胀和晨僵，活动后有所缓解。'
        tests = '血沉和C反应蛋白升高。类风湿因子和抗CCP抗体检测。关节超声评估滑膜炎。'
        doc = '医生注意到患者关节肿胀、压痛，活动范围受限。'
        treat = '建议患者予以非甾体抗炎药和改善病情抗风湿药治疗。'
        disch = '出院时，患者关节疼痛和肿胀减轻。建议患者规律服药，定期复查。'
    elif '结缔组织' in c or '重叠' in c:
        hist = '患者出现多系统症状，检查发现重叠性结缔组织病，遂来院就诊。'
        comp = '患者主诉关节疼痛、皮肤改变和乏力，伴有雷诺现象。'
        tests = '自身抗体检测（ANA、抗dsDNA、抗Sm等）阳性。血沉升高。'
        doc = '医生注意到患者有面部红斑、手指皮肤硬化和关节肿胀。'
        treat = '建议患者予以糖皮质激素和免疫抑制剂治疗。'
        disch = '出院时，患者症状有所改善。建议患者规律服药，定期复查。'
    elif '肩手' in c:
        hist = '患者因肩部疼痛和手部肿胀就诊，诊断为肩手综合征，遂来院治疗。'
        comp = '患者主诉肩部疼痛和活动受限，手部肿胀、疼痛和温度改变。'
        tests = 'X线排除骨折。骨密度检测。交感神经评估。'
        doc = '医生注意到患者手部肿胀、皮温改变，肩关节活动受限。'
        treat = '建议患者进行物理治疗和交感神经阻滞，辅以药物治疗。'
        disch = '出院时，患者疼痛和肿胀减轻。建议患者继续康复训练，定期复查。'
    else:
        hist = '患者因风湿免疫相关症状就诊，经检查确诊。'
        comp = '患者主诉关节疼痛或皮肤改变。'
        tests = '自身抗体检测异常。'
        doc = '医生注意到患者有关节或皮肤异常。'
        treat = '建议患者针对病因治疗。'
        disch = '出院时，患者症状改善。建议患者定期复查。'
    return fmt(hist, comp, tests, all_diag, text, doc, treat, disch, age, gender, eth)


def gen_vasc(text, nr, diags):
    age, gender, eth = demo()
    primary = diags[0] if diags else text
    all_diag = '、'.join(diags) if len(diags) > 1 else primary
    c = text + ' ' + nr
    if '动脉' in c or '闭塞' in c:
        hist = '患者出现足部发凉和间歇性跛行，遂来院就诊。'
        comp = '患者主诉足背发凉、麻木，行走后小腿疼痛，休息后缓解。'
        tests = '下肢动脉超声及CT血管造影提示足背动脉闭塞。'
        doc = '医生注意到患者足背动脉搏动减弱或消失，足部皮温降低。'
        treat = '建议患者行血管重建或介入治疗，辅以抗血小板和扩血管药物。'
        disch = '出院时，患者下肢缺血症状改善。建议患者戒烟，定期复查血管超声。'
    else:
        hist = '患者因血管相关症状就诊，经检查确诊。'
        comp = '患者主诉肢体发凉或疼痛。'
        tests = '血管超声提示异常。'
        doc = '医生注意到患者有血管异常体征。'
        treat = '建议患者针对病因治疗。'
        disch = '出院时，患者症状改善。建议患者定期复查。'
    return fmt(hist, comp, tests, all_diag, text, doc, treat, disch, age, gender, eth)


def gen_psych(text, nr, diags):
    age, gender, eth = demo()
    primary = diags[0] if diags else text
    all_diag = '、'.join(diags) if len(diags) > 1 else primary
    c = text + ' ' + nr
    if '偏执' in c or '妄想' in c:
        hist = '患者家属反映患者近期行为异常，多疑敏感，遂来院就诊。'
        comp = '患者主诉被人跟踪和监视，存在系统性被害妄想。情感反应欠协调。'
        tests = '精神状态检查提示妄想性障碍。心理量表评估。排除器质性脑病。'
        doc = '医生注意到患者意识清晰，但存在固定妄想，无自知力。'
        treat = '建议患者予以抗精神病药物治疗，辅以心理治疗。'
        disch = '出院时，患者妄想症状有所缓解。建议患者规律服药，定期随访。'
    else:
        hist = '患者因精神症状就诊，经评估确诊。'
        comp = '患者主诉情绪或行为异常。'
        tests = '精神状态检查提示异常。'
        doc = '医生注意到患者有精神症状。'
        treat = '建议患者药物治疗辅以心理治疗。'
        disch = '出院时，患者症状改善。建议患者规律服药，定期随访。'
    return fmt(hist, comp, tests, all_diag, text, doc, treat, disch, age, gender, eth)


def gen_ped(text, nr, diags):
    age = random.randint(1, 12)
    gender = random.choice(['男性', '女性'])
    eth = random.choice(['白种人', '黄种人', '黑种人'])
    primary = diags[0] if diags else text
    all_diag = '、'.join(diags) if len(diags) > 1 else primary
    c = text + ' ' + nr
    if '染色体' in c or '胎儿' in c:
        hist = '孕期产检发现胎儿染色体异常，遂来院遗传咨询。'
        comp = '孕妇主诉无明显不适，产前筛查提示胎儿染色体发育异常风险增高。'
        tests = '羊水穿刺染色体核型分析确诊。超声评估胎儿发育情况。'
        doc = '医生注意到孕妇一般情况可，超声提示胎儿部分指标异常。'
        treat = '建议孕妇进行遗传咨询，根据染色体异常类型评估预后和后续方案。'
        disch = '出院时，孕妇情绪稳定。建议孕妇定期产检，密切随访胎儿发育。'
    elif '发育' in c or '小头' in c or '精神运动' in c:
        hist = '家长发现患儿发育落后于同龄儿童，遂来院就诊。'
        comp = '患儿家长主诉患儿头围偏小，运动和语言发育落后于同龄儿童。'
        tests = '头颅MRI评估脑发育情况。发育量表评估发育水平。染色体检查排除遗传综合征。'
        doc = '医生注意到患儿头围小于正常范围，肌张力可异常。'
        treat = '建议患儿进行早期干预和康复训练，定期评估发育进展。'
        disch = '出院时，制定康复训练计划。建议家长坚持训练，定期随访评估。'
    else:
        hist = '患儿因发育异常就诊，经检查确诊。'
        comp = '患儿家长主诉患儿发育异常。'
        tests = '相关检查提示异常。'
        doc = '医生注意到患儿有发育异常体征。'
        treat = '建议患儿针对病因治疗和康复训练。'
        disch = '出院时，制定治疗计划。建议家长定期随访。'
    return fmt(hist, comp, tests, all_diag, text, doc, treat, disch, age, gender, eth)


def gen_trauma(text, nr, diags):
    age, gender, eth = demo()
    primary = diags[0] if diags else text
    all_diag = '、'.join(diags) if len(diags) > 1 else primary
    c = text + ' ' + nr
    if '刺伤' in c:
        hist = '患者因锐器刺伤就诊，遂来院急诊。'
        comp = '患者主诉左膝刺伤处疼痛，伴有出血。'
        tests = 'X线排除骨折和异物。伤口评估深度和范围。'
        doc = '医生注意到患者左膝可见刺伤伤口，有活动性出血。'
        treat = '建议患者行伤口清创缝合术，预防性使用抗生素和破伤风抗毒素。'
        disch = '出院时，患者伤口愈合良好。建议患者定期换药，注意伤口护理。'
    elif '裂伤' in c or '软腭' in c:
        hist = '患者因外伤导致软腭裂伤，遂来院就诊。'
        comp = '患者主诉口腔疼痛，出血，吞咽困难。'
        tests = '口腔检查评估裂伤范围。'
        doc = '医生注意到患者左侧软腭可见裂伤伤口。'
        treat = '建议患者行软腭裂伤清创缝合术，辅以抗感染治疗。'
        disch = '出院时，患者伤口愈合良好。建议患者注意口腔卫生，定期复查。'
    elif '软组织' in c:
        hist = '患者因外伤导致右小腿皮肤软组织损伤，遂来院就诊。'
        comp = '患者主诉右小腿疼痛、肿胀，皮肤可见擦伤和淤青。'
        tests = 'X线排除骨折。评估软组织损伤范围。'
        doc = '医生注意到患者右小腿肿胀、压痛，皮肤可见擦伤和淤斑。'
        treat = '建议患者予以清创包扎，冷敷，辅以消肿止痛药物。'
        disch = '出院时，患者肿胀和疼痛减轻。建议患者注意休息，定期复查。'
    else:
        hist = '患者因外伤就诊，经检查确诊。'
        comp = '患者主诉受伤部位疼痛和肿胀。'
        tests = 'X线排除骨折。'
        doc = '医生注意到患者受伤部位有肿胀和压痛。'
        treat = '建议患者对症治疗。'
        disch = '出院时，患者症状改善。建议患者注意休息。'
    return fmt(hist, comp, tests, all_diag, text, doc, treat, disch, age, gender, eth)


def gen_inf(text, nr, diags):
    age, gender, eth = demo()
    primary = diags[0] if diags else text
    all_diag = '、'.join(diags) if len(diags) > 1 else primary
    c = text + ' ' + nr
    if '发热' in c:
        hist = '患者出现发热，伴有多个系统症状，遂来院就诊。'
        comp = '患者主诉发热，体温最高达39摄氏度，伴有头痛、咽痛和尿路刺激症状。'
        tests = '血常规提示白细胞升高。尿常规提示泌尿道感染。咽拭子培养。'
        doc = '医生注意到患者咽部充血，扁桃体肿大。'
        treat = '建议患者予以抗生素治疗，对症退热，多饮水休息。'
        disch = '出院时，患者体温恢复正常，症状缓解。建议患者注意休息，多饮水。'
    else:
        hist = '患者因感染症状就诊，经检查确诊。'
        comp = '患者主诉发热或局部感染症状。'
        tests = '相关检查提示感染。'
        doc = '医生注意到患者有感染体征。'
        treat = '建议患者抗感染治疗。'
        disch = '出院时，患者症状改善。建议患者注意休息。'
    return fmt(hist, comp, tests, all_diag, text, doc, treat, disch, age, gender, eth)


def gen_pharm(text, nr, diags):
    age, gender, eth = demo()
    primary = diags[0] if diags else text
    all_diag = '、'.join(diags) if len(diags) > 1 else primary
    c = text + ' ' + nr
    hist = '患者用药后出现不良反应，遂来院就诊。'
    comp = '患者主诉用药后出现皮疹、恶心、头晕等不适症状。'
    tests = '详细询问用药史。血常规及肝肾功能评估器官损害。'
    doc = '医生注意到患者有药物过敏或不良反应的表现。'
    treat = '建议患者立即停用可疑药物，予以对症治疗，记录药物不良反应。'
    disch = '出院时，患者不良反应症状缓解。建议患者避免再次使用相关药物。'
    return fmt(hist, comp, tests, all_diag, text, doc, treat, disch, age, gender, eth)


def gen_general(text, nr, diags):
    age, gender, eth = demo()
    primary = diags[0] if diags else text
    all_diag = '、'.join(diags) if len(diags) > 1 else primary
    c = text + ' ' + nr
    hist = '患者因身体不适就诊，经详细检查评估病情。'
    comp = '患者主诉相关症状，影响日常生活。'
    tests = '相关检查提示异常，结合临床评估确诊。'
    doc = '医生注意到患者有相应的临床体征。'
    treat = '建议患者针对病因治疗，辅以对症支持。'
    disch = '出院时，患者症状有所改善。建议患者定期复查，注意休息。'
    return fmt(hist, comp, tests, all_diag, text, doc, treat, disch, age, gender, eth)


GENS = {
    'onc': gen_onc, 'card': gen_card, 'neuro': gen_neuro,
    'gyn': gen_gyn, 'uro': gen_uro, 'gi': gen_gi,
    'endo': gen_endo, 'hem': gen_hem, 'resp': gen_resp,
    'ent': gen_ent, 'eye': gen_eye, 'derm': gen_derm,
    'rheum': gen_rheum, 'vasc': gen_vasc, 'ortho': gen_ortho,
    'psych': gen_psych, 'ped': gen_ped, 'trauma': gen_trauma,
    'inf': gen_inf, 'pharm': gen_pharm, 'gen': gen_general,
}


def generate(entry):
    text = entry['text']
    nr = entry['normalized_result']
    diags = parse_diag(nr)
    category = cat(text, nr)
    return GENS.get(category, gen_general)(text, nr, diags)


def main():
    with open(INPUT, 'r', encoding='utf-8') as f:
        data = json.load(f)
    first_100 = data[:100]
    result = []
    for entry in first_100:
        expanded = generate(entry)
        result.append({
            'id': entry['id'],
            'text': entry['text'],
            '扩写的文本': expanded,
            'normalized_result': entry['normalized_result']
        })
    with open(OUTPUT, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f'Generated {len(result)} entries -> {OUTPUT}')


if __name__ == '__main__':
    main()