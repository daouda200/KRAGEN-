import pandas as pd
import json

df = pd.read_csv('ontoPMDS_neo4j.csv')

# Extraire className du JSON
def extract_classname(json_str):
    try:
        data = json.loads(json_str)
        return data.get('className', json_str)
    except:
        return json_str

df['source_clean'] = df['source'].apply(extract_classname)
df['target_clean'] = df['target'].apply(extract_classname)

# Format KRAGEN complet avec labels
output = pd.DataFrame({
    'source': df['source_clean'],
    'source_label': df['source_label'],  # Gardez la colonne originale
    'relation': df['relationship_type'],
    'target': df['target_clean'],
    'target_label': df['target_label']   # Gardez la colonne originale
})

output.to_csv('ontoPMDS_cleaned.csv', index=False)
print("✅ Fichier nettoyé créé : ontoPMDS_cleaned.csv")
print(f"📊 {len(output)} lignes créées")
print(f"📋 Colonnes : {list(output.columns)}")