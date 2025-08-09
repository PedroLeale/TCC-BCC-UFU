import pandas as pd
import os

def filter_tornado_cash(input_file, output_file):
    """
    Filtra os endereços classificados como 'tornado_cash' e salva em um novo arquivo.
    
    :param input_file: Caminho do arquivo de entrada (CSV).
    :param output_file: Caminho do arquivo de saída (CSV).
    """
    # Carregar o arquivo CSV
    data = pd.read_csv(input_file, sep='\t')
    
    # Filtrar os endereços classificados como 'tornado_cash'
    tornado_addresses = data[data['classification'] == 'tornado_cash']
    
    # Salvar em um novo arquivo CSV
    tornado_addresses.to_csv(output_file, sep='\t', index=False)
    print(f"Arquivo filtrado criado com sucesso: {output_file}")

if __name__ == "__main__":
    print(f"Diretório de trabalho atual: {os.getcwd()}")
    input_file = "../predictions/tornado_predictions_svm_20250721_175256.tsv"
    output_file = "../predictions/tornado_addresses_29_oct_2020_std_ver_SVM.tsv"
    filter_tornado_cash(input_file, output_file)
    print(f"Arquivo filtrado criado com sucesso: {output_file}")
