import pandas as pd
from scipy.stats import entropy
from tqdm import tqdm
file_path = "../../data/cut_for_machine_learning_train.tsv"

data = pd.read_csv(file_path, sep='\t', low_memory=False)

def calculate_entropy(values):
    """Calcula a entropia de uma lista de valores."""
    value_counts = pd.Series(values).value_counts(normalize=True) 
    return entropy(value_counts)  

tqdm.pandas(desc="Calculando métricas por recipient")

recipient_group = data.groupby('recipient').progress_apply(
    lambda group: pd.Series({
        'value_entropy': calculate_entropy(group['value']),
        'call_count_mean': group['call_count'].mean(),
        'call_count_std': group['call_count'].std(), 
        'fee_entropy': calculate_entropy(group['fee']),
        'internal_value_entropy': calculate_entropy(group['internal_value'])
    })
).reset_index()

output_file = "../../data/preprocess_tc10_29_oct_2020_std_FOR_SVM.tsv"
recipient_group.to_csv(output_file, sep='\t', index=False)
print(f"Arquivo preprocessado com sucesso: {output_file}")