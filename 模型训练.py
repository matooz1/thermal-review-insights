"""本地轻量差评分类模型训练脚本（6 分类逻辑回归）
依赖：pip install scikit-learn
运行后输出可直接粘贴到「分析工具.html」中的 weights 与 bias。
"""
import json
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

# 基于 Amazon US 热敏标签打印机高频差评场景构造的 6 类英文短语（每类 12 条，共 72 条）
# 0: 连接中断或配对失败 | 1: 走纸卡纸与定位 | 2: 打印清晰度与条码
# 3: 驱动与系统兼容   | 4: 软件与收费限制 | 5: 包装破损与硬件故障
CATEGORIES = [
    "连接中断或配对失败",
    "走纸卡纸与定位",
    "打印清晰度与条码",
    "驱动与系统兼容",
    "软件与收费限制",
    "包装破损与硬件故障",
]

TRAINING_DATA = [
    # 0: 连接中断或配对失败
    "bluetooth disconnected again|wireless connection drops constantly|unable to pair iphone|pairing failed bluetooth|wifi drops daily|lost wireless connection|reconnect takes forever|bluetooth disconnects every morning|cannot connect wirelessly|bluetooth pairing failed android|phone cannot find printer|connection keeps timing out",
    # 1: 走纸卡纸与定位
    "paper jams inside printer|labels jam fanfold|feed roller gets stuck|skips two labels every time|feed problem crooked|misaligned after calibration|paper stuck long runs|calibration alignment offset|skipping sheets wastes roll|pulls labels crooked|auto calibration fails offset|labels misaligned shipping",
    # 2: 打印清晰度与条码
    "blurry print unreadable|faint barcodes cannot scan|faded barcode white streaks|text too light darkness|blank print empty label|dark smudged ink streaks|cannot scan ups barcode|unreadable usps tracking barcode|poor print clarity|streaks down middle label|faded shipping label|light text maximum darkness",
    # 3: 驱动与系统兼容
    "windows driver fails install|mac installation failed|driver install crashed|macos sonoma drivers|setup installer crashes|windows setup error|usb port not recognized|mac driver incompatible|driver missing chromebook|software compatibility error|usb connection not detected|firmware update failed",
    # 4: 软件与收费限制
    "subscription required unlock|monthly fee label templates|app payment paywall|premium charges monthly|paid app required|subscription cost extra|monthly charges hidden|app subscription required|pay extra templates|forced account login app|mobile app paywall|template locked paid plan",
    # 5: 包装破损与硬件故障
    "arrived damaged broken|cracked cover out box|missing power adapter|dead on arrival|wont turn on power|power cable missing box|overheating burning smell|hardware defect rattling|broken lid damaged shipping|unit stopped working dead|defective thermal head|damaged package cracked",
]

texts = []
labels = []
for idx, line in enumerate(TRAINING_DATA):
    for phrase in line.split("|"):
        texts.append(phrase.strip())
        labels.append(idx)

# 使用纯小写英文字母分词，确保与前端 JS 正则 /[a-z]{2,}/g 100% 一致
vec = CountVectorizer(binary=True, stop_words="english", token_pattern=r"[a-z]{2,}")
X = vec.fit_transform(texts)
model = LogisticRegression(C=3.0, max_iter=1000).fit(X, labels)

weights = {
    str(word): model.coef_[:, col].round(6).tolist()
    for word, col in sorted(vec.vocabulary_.items())
}
bias = [round(float(b), 6) for b in model.intercept_]

print(f"// 类别数: {len(CATEGORIES)}, 样本数: {len(texts)}, 词表大小: {len(weights)}")
print(f"const weights={json.dumps(weights, ensure_ascii=False)};")
print(f"const bias={json.dumps(bias)};")
