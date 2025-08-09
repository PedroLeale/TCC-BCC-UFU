import joblib
import pandas as pd
from tqdm import tqdm
import time
import os
from datetime import datetime

model_path = "../../models/tornado_detector_svm_20250721_175231.pkl" 

print(f"Carregando o modelo: {model_path}")
bundle = joblib.load(model_path)
model = bundle['model']
scaler = bundle['scaler']
feature_cols = bundle['feature_cols']

preprocessed_file = "../../data/preprocess_tc10_29_oct_2020_std.tsv"
if not os.path.exists(preprocessed_file):
    raise FileNotFoundError(f"Arquivo preprocessado não encontrado: {preprocessed_file}")
data = pd.read_csv(preprocessed_file, sep='\t')

features = data[feature_cols]
features = features.fillna(features.mean())
features_scaled = scaler.transform(features)

tqdm.pandas(desc="Classificando endereços")
start_time = time.time()
data['classification'] = model.predict(features_scaled)
data['classification'] = data['classification'].map({1: 'tornado_cash', 0: 'não_tornado'})

end_time = time.time()
elapsed_time = end_time - start_time
print(f"\n⏱️ Tempo total de processamento: {elapsed_time:.2f} segundos")

date_time = datetime.now().strftime("%Y%m%d_%H%M%S")
output_file = f"../../predictions/tornado_predictions_svm_{date_time}.tsv"
os.makedirs(os.path.dirname(output_file), exist_ok=True)
data[['recipient', 'classification']].to_csv(output_file, sep='\t', index=False)
print(f"\n💾 Classificações salvas em: {output_file}")