import os
import pandas as pd
import json
import pprint
import ast

import dask.dataframe as dd

_CLASS_DESCRIPTIONS = {
    "FIM": "FIM (Frequent Itemset Mining) is a PMDS task that finds all itemsets appearing at least as often as a minimum support threshold in a data stream.",
    "HUIM": "HUIM (High-Utility Itemset Mining) is a PMDS task that mines itemsets with high utility (e.g., profit) from a data stream, not just frequency.",
    "UFIM": "UFIM (Uncertain Frequent Itemset Mining) is a PMDS task that mines frequent itemsets from uncertain or probabilistic data streams.",
    "FI": "FI (Frequent Itemset) is a pattern specification for itemsets that appear with a frequency above the minimum support threshold.",
    "CI": "CI (Closed Itemset) is a frequent itemset with no proper superset having the same support, providing a lossless compact representation.",
    "MFI": "MFI (Maximal Frequent Itemset) is a frequent itemset with no frequent proper superset, used for compact representation.",
    "HUI": "HUI (High-Utility Itemset) is an itemset whose total utility (e.g., revenue) exceeds a minimum utility threshold.",
    "HAUI": "HAUI (High Average-Utility Itemset) is an itemset whose average utility per item exceeds a minimum threshold.",
    "UFI": "UFI (Uncertain Frequent Itemset) is a frequent itemset mined from uncertain data where items have existential probabilities.",
    "EFI": "EFI (Expected Frequent Itemset) is an uncertain frequent itemset based on expected support over probabilistic data.",
    "PFI": "PFI (Probabilistic Frequent Itemset) is an uncertain frequent itemset satisfying a probabilistic frequency constraint.",
    "Exact": "Exact algorithms produce complete, lossless results with no false positives or false negatives.",
    "Approximate": "Approximate algorithms trade result completeness for speed or memory, potentially producing false positives or false negatives.",
    "False_positive": "False_positive is a type of approximate result where the algorithm may return patterns that do not truly meet the threshold.",
    "False_negative": "False_negative is a type of approximate result where the algorithm may miss patterns that truly meet the threshold.",
    "Apriori": "The Apriori approach generates candidate itemsets level by level and prunes them using the anti-monotone property.",
    "Pattern_growth": "The Pattern_growth approach grows patterns directly from a compressed tree structure (e.g., FP-tree) without candidate generation.",
    "Hybrid": "The Hybrid approach combines elements of both Apriori and Pattern_growth strategies.",
    "decay": "The decay window model assigns exponentially decreasing weights to older transactions, emphasizing recent data.",
    "landmark": "The landmark window model processes all data from a fixed starting point (landmark) to the current transaction.",
    "sliding": "The sliding window model maintains a fixed-size window of the most recent transactions.",
    "fixed_size": "The fixed_size sliding window keeps a fixed number of the most recent transactions.",
    "variable_size": "The variable_size sliding window adapts its size based on time or other criteria.",
    "tilted": "The tilted time window model uses multiple granularities, keeping fine-grained recent data and coarser older data.",
    "Per_batch": "Per_batch update processes transactions in groups (batches) rather than one by one.",
    "Per_transaction": "Per_transaction update processes each incoming transaction individually.",
    "Time_sensitive": "Time_sensitive is a per-batch update strategy that triggers processing based on elapsed time.",
    "Transaction_sensitive": "Transaction_sensitive is a per-batch update strategy that triggers processing after a fixed number of transactions.",
    "PMDS_algorithm_specification": "PMDS_algorithm_specification is the base class for all pattern mining on data streams algorithms.",
    "PMDS_task": "PMDS_task represents the mining task performed by a PMDS algorithm (e.g., FIM, HUIM, UFIM).",
    "Pattern_specification": "Pattern_specification defines the type of patterns mined (e.g., FI, CI, HUI).",
    "Accuracy": "Accuracy describes whether an algorithm produces exact or approximate results.",
    "Approach": "Approach describes the algorithmic strategy used (e.g., Apriori, Pattern_growth, Hybrid).",
    "Model_specification": "Model_specification describes the data stream window model used (e.g., sliding, landmark, decay, tilted).",
    "Update_type": "Update_type describes how the algorithm processes new transactions (per_batch or per_transaction).",
    "Stream_specification": "Stream_specification describes properties of the data stream processed by the algorithm.",
    "data_specification": "data_specification describes properties of the data items in the stream.",
    "data_type": "data_type describes the type of data items in the stream (e.g., sequence data).",
}

def _class_description(class_name: str) -> str:
    return _CLASS_DESCRIPTIONS.get(class_name, class_name + " is a concept in the PMDS ontology.")

def mk_dir(directory):
    os.makedirs(directory, exist_ok=True)

# def read_file(input_csv_file):
#     df = pd.read_csv(input_csv_file)
#     return df

def read_file(input_csv_file, chunk_size=5):
    ddf = dd.read_csv(input_csv_file, blocksize=chunk_size * 1000)
    return ddf

def convert_csv(ddf, config):
    unique_nodes = get_unique_nodes(ddf)
    dataset1 = generate_unique_node_dataset(unique_nodes)
    dataset2 = generate_relationship_dataset(ddf)
    dataset_1 = pd.DataFrame(dataset1).T
    dataset_2 = pd.DataFrame(dataset2).T
    processed_ddf = pd.concat([dataset_1,dataset_2])
    processed_ddf = dd.from_pandas(processed_ddf, npartitions=1)
    return processed_ddf

def get_unique_nodes_no_dask(df):
    unique_nodes = pd.DataFrame(df[["source","source_label"]].values)
    unique_nodes = pd.concat([unique_nodes,pd.DataFrame(df[["target","target_label"]].values)])
    unique_nodes = unique_nodes.drop_duplicates()
    unique_nodes.columns = ["id","label"]
    #reindex unique nodes
    unique_nodes = unique_nodes.reset_index(drop=True)
    
    return unique_nodes

def get_unique_nodes(ddf):
    """Extracts unique nodes from a Dask DataFrame.

    Args:
        ddf (dd.DataFrame): The Dask DataFrame to process.

    Returns:
        dd.DataFrame: A Dask DataFrame containing unique nodes and their labels.
    """

    unique_nodes_source = (
        ddf[["source", "source_label"]].drop_duplicates()
        .compute()  # Materialize to avoid unnecessary shuffling
    )
    unique_nodes_source.columns = ["id", "label"]
    
    unique_nodes_target = (
        ddf[["target", "target_label"]].drop_duplicates()
        .compute()  # Materialize to avoid unnecessary shuffling
    )
    unique_nodes_target.columns = ["id", "label"]
    
    unique_nodes = dd.concat([unique_nodes_source, unique_nodes_target]).drop_duplicates().compute()

    unique_nodes = unique_nodes.reset_index(drop=True)

    return unique_nodes

def generate_unique_node_dataset(unique_nodes):
    dataset = {}
    index = 0
    
    
    for type in unique_nodes["label"].unique():
        temp = unique_nodes[unique_nodes["label"]==type].copy()
        for i in range(temp.shape[0]):
            # print(temp.iloc[i]["id"])
            id = temp.iloc[i]["id"]
            # pprint.pprint(id)
            # json.dumps(id)
            #escape single quotes
            # id = id.replace("'","\\'")
            # convert string into json after escaping single and double quotes. replace single quotes with double quotes
            # id = json.dumps(eval(id))
            id = ast.literal_eval(id)
            # print(id)
            # id = parse_json_string(id)
    
            match type:
                case "Gene":
                    statement = "Gene " + id["geneSymbol"] + " is a "+id["typeOfGene"] + " gene for " + id["commonName"]
                    # print(statement)
                    query = "What does the gene " + id["geneSymbol"] + " do?"
                    # print(query)
    
                #drugs should be set as relationships to the disease
                case "Drug":
                    continue
                #disease should be set as relationships to the gene
                case "Disease":
                    continue
                case "Symptom":
                    continue
                case "BodyPart":
                    continue
                case "Pathway":
                    continue
                case "BiologicalProcess":
                    continue
                case "CellularComponent":
                    continue
                case "MolecularFunction":
                    continue
                case "DrugClass":
                    continue
                case "Class":
                    class_name = id["className"]
                    query = "What is " + class_name + "?"
                    statement = _class_description(class_name)
                case "Algorithm":
                    algo_name = id["commonName"]
                    year = id.get("publicationYear", "unknown year")
                    citations = id.get("numberOfCitation", "0")
                    query = "What is the " + algo_name + " algorithm?"
                    statement = (
                        algo_name + " is a pattern mining on data streams (PMDS) algorithm"
                        + " published in " + year
                        + " with " + citations + " citations."
                    )
                case _:
                    continue
            dataset[index] = {"query":query,"statement":statement}
            index += 1
    return dataset

def convert_relation(relation):
    match relation:
        case "chemical or drug binds the gene" | "chemical or drug increases the gene expression" | "chemical or drug decreases the gene expression" | \
            "chemical or drug in the drug class" | "chemical or drug treats the disease" | "chemical or drug causes effect to the disease" | \
                "gene participates in the biological process" | "gene interacts with the gene" | "body part over-expresses the gene" | \
                    "body part under-expresses the gene":
            return " because the " + relation
        case "gene in the pathway":
            return " because the gene is in the pathway"
        case "symptom manifestation of the disease":
            return " because the symptom is a manifestation of the disease"
        case "disease localizes to anatomy or body part":
            return " because the disease localizes to the body part"
        case _:
            return ""
def generate_relationship_dataset(df):
    # df = pd.DataFrame(df[["source","source_label","target","target_label","relationship_type"]].values)
    # df.columns = ["source","source_label","target","target_label","relationship_type"]
    
    df = df[["source", "source_label", "target", "target_label", "relationship_type"]]
    
    dataset2 = {}
    index = 0
    for source_label in df["source_label"].unique().compute():
        print(source_label)
        temp = df[df["source_label"]==source_label]
        #'Gene', 'Drug', 'Disease', 'Symptom', 'BodyPart'
        match source_label:
            case "Gene":
                for target_label in temp["target_label"].unique().compute():
                    temp2 = temp[temp["target_label"]==target_label]
                    temp2 = temp2.compute().reset_index(drop=True)
                    for i in temp2.index:
                        source = temp2.iloc[i]["source"]
                        source = ast.literal_eval(source)
                        target = temp2.iloc[i]["target"]
                        target = ast.literal_eval(target)
                        relation = temp2.iloc[i]["relationship_type"]
                        match target_label:
                            #['Pathway' 'Gene' 'BiologicalProcess' 'CellularComponent' 'MolecularFunction' 'Disease']
                            case "Pathway":
                                query = "What pathway is the gene " + source["geneSymbol"] + " involved in?"
                                statement = "The gene " + source["geneSymbol"] + " is involved in the " + target["commonName"] + " pathway"
                                # print(query,statement)
                            case "Gene":
                                query = "What gene is associated with " + source["geneSymbol"] + "?"
                                statement = "The gene " + source["geneSymbol"] + " is associated with the gene " + target["geneSymbol"]
                                # print(query,statement)
                            case "BiologicalProcess":
                                query = "What biological process is the gene " + source["geneSymbol"] + " involved in?"
                                statement = "The gene " + source["geneSymbol"] + " is involved in the biological process " + target["commonName"]
                                # print(query,statement)
                            case "CellularComponent":
                                query = "What cellular component is the gene " + source["geneSymbol"] + " involved in?"
                                statement = "The gene " + source["geneSymbol"] + " is involved in the cellular component " + target["commonName"]
                                # print(query,statement)
                            case "MolecularFunction":
                                query = "What molecular function is the gene " + source["geneSymbol"] + " involved in?"
                                statement = "The gene " + source["geneSymbol"] + " is involved in the molecular function " + target["commonName"]
                                # print(query,statement)
                            case "Disease":
                                query = "What disease is the gene " + source["geneSymbol"] + " associated with?"
                                statement = "The gene " + source["geneSymbol"] + " is associated with the disease " + target["commonName"]
                                # print(query,statement)
    
                        statement += convert_relation(relation)
                        dataset2[index] = {"query":query,"statement":statement}
                        index += 1
                continue
            case "Drug": 
                print(source_label,temp["target_label"].unique().compute())
                for target_label in temp["target_label"].unique().compute():
                    temp2 = temp[temp["target_label"]==target_label]
                    temp2 = temp2.compute().reset_index(drop=True)
                    for i in temp2.index:
                        source = temp2.loc[i]["source"]
                        print(source)
                        source = ast.literal_eval(source)
                        target = temp2.loc[i]["target"]
                        target = ast.literal_eval(target)
                        relation = temp2.loc[i]["relationship_type"]
                        match target_label:
                            #['Gene' 'DrugClass' 'Disease']
                            case "Gene":
                                query = "What gene is the drug " + source["commonName"] + " associated with?"
                                statement = "The gene " + target["geneSymbol"] + " is associated with the drug " + source["commonName"]
                                # print(query,statement)
                            case "DrugClass":
                                query = "What drug class is the drug " + source["commonName"] + " part of?"
                                statement = "The drug " + source["commonName"] + " is part of the " + target["commonName"] + " drug class"
                                # print(query,statement)
                            case "Disease":
                                query = "What disease is the drug " + source["commonName"] + " associated with?"
                                statement = "The drug " + source["commonName"] + " is associated with " + target["commonName"]
                                # print(query,statement)
                        statement += convert_relation(relation)
                        dataset2[index] = {"query":query,"statement":statement}
                        index += 1
                    
                
                continue
            case "Disease":
                print(source_label)
                print(temp["target_label"].unique().compute())
                for target_label in temp["target_label"].unique().compute():
                    temp2 = temp[temp["target_label"]==target_label]
                    temp2 = temp2.compute().reset_index(drop=True)
                    for i in temp2.index:
                        source = temp2.iloc[i]["source"]
                        source = ast.literal_eval(source)
                        target = temp2.iloc[i]["target"]
                        target = ast.literal_eval(target)
                        relation = temp2.iloc[i]["relationship_type"]
                        match target_label:
                            #['BodyPart' 'Disease']
                            case "BodyPart":
                                query = "What body part is affected by " + source["commonName"] + "?"
                                statement = "The "+target["commonName"] + " is associated with " + source["commonName"]
                                # print(query,statement)
                            case "Disease":
                                query = "What disease is associated with " + source["commonName"] + "?"
                                statement = "The disease " + source["commonName"] + " is associated with " + target["commonName"]
                                # print(query,statement)
                        statement += convert_relation(relation)
                        dataset2[index] = {"query":query,"statement":statement}
                        index += 1
                continue
            case "Symptom":
                print(source_label)
                print(temp["target_label"].unique().compute())
                for target_label in temp["target_label"].unique().compute():
                    temp2 = temp[temp["target_label"]==target_label]
                    temp2 = temp2.compute().reset_index(drop=True)
                    for i in temp2.index:
                        source = temp2.iloc[i]["source"]
                        source = ast.literal_eval(source)
                        target = temp2.iloc[i]["target"]
                        target = ast.literal_eval(target)
                        relation = temp2.iloc[i]["relationship_type"]
                        match target_label:
                            #[['Disease']
                            case "Disease":
                                query = "What symptom is associated with " + target["commonName"] + "?"
                                statement = source["commonName"] + " is associated with " + target["commonName"]
                                # print(query,statement)
                        statement += convert_relation(relation)
                        dataset2[index] = {"query":query,"statement":statement}
                        index += 1
                continue
            case "BodyPart":
                print(source_label)
                print(temp["target_label"].unique().compute())
                for target_label in temp["target_label"].unique().compute():
                    temp2 = temp[temp["target_label"]==target_label]
                    temp2 = temp2.compute().reset_index(drop=True)
                    for i in temp2.index:
                        source = temp2.iloc[i]["source"]
                        source = ast.literal_eval(source)
                        target = temp2.iloc[i]["target"]
                        target = ast.literal_eval(target)
                        relation = temp2.iloc[i]["relationship_type"]
                        match target_label:
                            #['Gene' ]
                            case "Gene":
                                query = "What body part is the gene " + target["geneSymbol"] + " associated with?"
                                statement = "The gene " + target["geneSymbol"] + " is associated with the " + source["commonName"]
                                # print(query,statement)
                        statement += convert_relation(relation)
                        dataset2[index] = {"query":query,"statement":statement}
                        index += 1
                continue
            case "Class":
                for target_label in temp["target_label"].unique().compute():
                    temp2 = temp[temp["target_label"]==target_label]
                    temp2 = temp2.compute().reset_index(drop=True)
                    for i in temp2.index:
                        source = temp2.iloc[i]["source"]
                        source = ast.literal_eval(source)
                        target = temp2.iloc[i]["target"]
                        target = ast.literal_eval(target)
                        relation = temp2.iloc[i]["relationship_type"]
                        src_name = source["className"]
                        tgt_name = target["className"]
                        match relation:
                            case "SUBCLASS_OF":
                                query = "What is " + src_name + " a subclass of?"
                                statement = (
                                    src_name + " is a subclass of " + tgt_name + ". "
                                    + _class_description(src_name)
                                )
                            case "IS_A":
                                query = "What type is " + src_name + "?"
                                statement = (
                                    src_name + " is a " + tgt_name + ". "
                                    + _class_description(src_name)
                                )
                            case _:
                                query = "What is the relationship between " + src_name + " and " + tgt_name + "?"
                                statement = src_name + " " + relation + " " + tgt_name
                        dataset2[index] = {"query":query,"statement":statement}
                        index += 1
                continue
            case "Algorithm":
                for target_label in temp["target_label"].unique().compute():
                    temp2 = temp[temp["target_label"]==target_label]
                    temp2 = temp2.compute().reset_index(drop=True)
                    for i in temp2.index:
                        source = temp2.iloc[i]["source"]
                        source = ast.literal_eval(source)
                        target = temp2.iloc[i]["target"]
                        target = ast.literal_eval(target)
                        relation = temp2.iloc[i]["relationship_type"]
                        src_name = source["commonName"]
                        tgt_name = target["className"]
                        year = source.get("publicationYear", "unknown year")
                        citations = source.get("numberOfCitation", "0")
                        match relation:
                            case "IS_A":
                                query = "What type of algorithm is " + src_name + "?"
                                statement = (
                                    src_name + " is a " + tgt_name + " algorithm"
                                    + ", published in " + year
                                    + " with " + citations + " citations."
                                    + " " + _class_description(tgt_name)
                                )
                            case _:
                                query = "What is the relationship between " + src_name + " and " + tgt_name + "?"
                                statement = src_name + " " + relation + " " + tgt_name
                        dataset2[index] = {"query":query,"statement":statement}
                        index += 1
                continue

    return dataset2

# Save the Dask DataFrame to CSV files
def save_csv(ddf, directory, filename):
    ddf.to_csv(os.path.join(directory, filename), index=False, single_file=True)

def run(config):
    ddf = read_file(config['input_file'])
    converted_ddf = convert_csv(ddf,config)
    mk_dir(config['output_directory'])
    save_csv(converted_ddf, config['output_directory'], config['output_filename'])