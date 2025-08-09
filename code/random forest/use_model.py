import joblib
import pandas as pd
from tqdm import tqdm  
import time
import os
from datetime import datetime

model_path = "models/tornado_detector_20250501_232333.pkl" 

print(f"Carregando o modelo: {model_path}")
model = joblib.load(model_path)

def classify_address(features):
    feature_names = ['value_entropy', 'call_count_mean', 'call_count_std', 'fee_entropy', 'internal_value_entropy']
    features_df = pd.DataFrame([features], columns=feature_names)
    proba = model.predict_proba(features_df)[0][1]
    return "tornado_cash" if proba > 0.5 else "não_tornado"

preprocessed_file = "data/preprocess_tc10_29_oct_2020_std.tsv"
if not os.path.exists(preprocessed_file):
    raise FileNotFoundError(f"Arquivo pré-processado não encontrado: {preprocessed_file}")
data = pd.read_csv(preprocessed_file, sep='\t')

features = data[['value_entropy', 'call_count_mean', 'call_count_std', 'fee_entropy', 'internal_value_entropy']]

tqdm.pandas(desc="Classificando endereços")

start_time = time.time()

data['classification'] = features.progress_apply(lambda row: classify_address(row.values), axis=1)

end_time = time.time()
elapsed_time = end_time - start_time
print(f"\n⏱️ Tempo total de processamento: {elapsed_time:.2f} segundos")

date_time = datetime.now().strftime("%Y%m%d_%H%M%S")
output_file = f"predictions/tornado_predictions_{date_time}.tsv"
os.makedirs(os.path.dirname(output_file), exist_ok=True) 
data[['recipient', 'classification']].to_csv(output_file, sep='\t', index=False)
print(f"\n💾 Classificações salvas em: {output_file}")