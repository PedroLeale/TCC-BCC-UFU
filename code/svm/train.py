import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
import joblib
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger()

file_path = "../../data/preprocess_tc10_29_oct_2020_std_FOR_SVM.tsv"
data = pd.read_csv(file_path, sep='\t')

TORNADO_ADDRESS = "0x910cbd523d972eb0a6f4cae4618ad62622b39dbf".lower()
data['is_tornado'] = data['recipient'].str.lower().eq(TORNADO_ADDRESS).astype(int)

logger.info("\nDistribuição das Classes:")
logger.info(data['is_tornado'].value_counts())

feature_cols = [
    'value_entropy', 'call_count_mean', 'call_count_std',
    'fee_entropy', 'internal_value_entropy'
]
X = data[feature_cols]
y = data['is_tornado']

X = X.fillna(X.mean())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

logger.info("Treinando o modelo SVM...")
model = SVC(kernel='rbf', class_weight='balanced', probability=True, random_state=42)
model.fit(X_scaled, y)

logger.info("Avaliando o modelo com validação cruzada...")
cv_scores = cross_val_score(model, X_scaled, y, cv=5, scoring='f1')
logger.info(f"F1-Score médio na validação cruzada: {cv_scores.mean():.4f}")

logger.info("\n🔥 Relatório de Classificação (dados originais):")
print(classification_report(y, model.predict(X_scaled)))

cm = confusion_matrix(y, model.predict(X_scaled))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
disp.plot()

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
model_path = f"../../models/tornado_detector_svm_{timestamp}.pkl"
joblib.dump({
    'model': model,
    'scaler': scaler,
    'feature_cols': feature_cols
}, model_path)
logger.info(f"\n💾 Modelo SVM salvo em: {model_path}")