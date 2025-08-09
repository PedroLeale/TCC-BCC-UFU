import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from imblearn.over_sampling import RandomOverSampler
import joblib
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger()

file_path = "data/preprocess_tc10_std_train.tsv"
data = pd.read_csv(file_path, sep='\t')

TORNADO_ADDRESS = "0x910cbd523d972eb0a6f4cae4618ad62622b39dbf".lower()

data['is_tornado'] = data['recipient'].str.lower().eq(TORNADO_ADDRESS).astype(int)

logger.info("\nDistribuição das Classes:")
logger.info(data['is_tornado'].value_counts())

X = data[['value_entropy', 'call_count_mean', 'call_count_std', 'fee_entropy', 'internal_value_entropy']]
y = data['is_tornado']

ros = RandomOverSampler(random_state=42)
X_res, y_res = ros.fit_resample(X, y)

X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)


logger.info("Treinando o modelo...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    class_weight='balanced',
    random_state=42
)

model.fit(X_train, y_train)

logger.info("Avaliando o modelo com validação cruzada...")
cv_scores = cross_val_score(model, X_res, y_res, cv=5, scoring='f1')
logger.info(f"F1-Score médio na validação cruzada: {cv_scores.mean():.4f}")

logger.info("\n🔥 Relatório de Classificação no conjunto de teste:")
print(classification_report(y_test, model.predict(X_test)))

cm = confusion_matrix(y_test, model.predict(X_test))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
disp.plot()

logger.info("\nImportância das Features:")
feature_names = ['value_entropy', 'call_count_mean', 'call_count_std', 'fee_entropy', 'internal_value_entropy']
importances = model.feature_importances_
for name, importance in zip(feature_names, importances):
    logger.info(f"{name}: {importance:.4f}")

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
model_path = f"models/tornado_detector_{timestamp}.pkl"
joblib.dump(model, model_path)
logger.info(f"\n💾 Modelo salvo em: {model_path}")

def classify_address(features):
    features_df = pd.DataFrame([features], columns=feature_names)
    proba = model.predict_proba(features_df)[0][1]
    return "tornado_cash" if proba > 0.5 else "não_tornado"