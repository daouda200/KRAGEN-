import os
import pandas as pd
from dotenv import load_dotenv
import numpy as np
import ast
import time
from dask.distributed import Client, as_completed
import dask.dataframe as dd

import logging

# Import our Sentence Transformer wrapper instead of OpenAI
from sentence_transformer_wrapper import get_embedding_model


# Specify the path to 'kragen.env' file instead of the default '.env' file
kragen_env_path = os.path.join(os.getcwd(), 'config', 'kragen.env')
load_dotenv(kragen_env_path)  # This loads the variables from 'kragen.env'


input_dir = os.getenv('INPUT_DIR_FOR_EMBEDDING')
print("7-input_dir:", input_dir)
# OUTPUT_DIR_FOR_EMBEDDING
output_dir = os.getenv('OUTPUT_DIR_FOR_EMBEDDING')
print("7-output_dir:", output_dir)

dotenv_path = os.path.join(os.getcwd(), '.env')
load_dotenv(dotenv_path, override=True)

# Get the embedding model name from environment or use default
embedding_model_name = os.getenv('EMBEDDING_MODEL', 'all-MiniLM-L6-v2')
print(f"Using local embedding model: {embedding_model_name}")

# Initialize the embedding model
embedding_model = get_embedding_model(embedding_model_name)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def get_embedding(text, engine=None):
    """
    Get embeddings using Sentence Transformers (local, free).
    
    Args:
        text: The text to embed
        engine: Ignored - kept for compatibility with old code
    
    Returns:
        List of floats representing the embedding
    """
    return embedding_model.get_embedding(text)

# search through the reviews for a specific product
def search_docs(df, user_query, top_n=3, to_print=False):

    embedding = get_embedding(user_query)

    df['query_embedding'] = df['query_embedding'].apply(ast.literal_eval)
    df["similarities"] = df['query_embedding'].apply(lambda x: cosine_similarity(x, embedding))

    res = (
        df.sort_values("similarities", ascending=False)
        .head(top_n)
    )
    # if to_print:
    #     display(res)
    return res


def extractUsefulInfoFromData(data_origin_converted, query):
    print("query:", query)
    print("data_origin_converted[train][0]:", data_origin_converted["train"][0])

    len_data_origin_converted = len(data_origin_converted["train"])

    # Local text embedding for query and each in data_origin_converted["train"]
    # No API calls needed - all done locally!




def process_csv_dask(file_path):
    try:
        df = pd.read_csv(file_path)
        
        logger.info(f"Processing {file_path} - Generating embeddings locally...")
        
        # Generate embeddings using local model (no API calls!)
        df["query_embedding"] = df["query"].apply(
            lambda x: get_embedding(x)
        )
        df["statement_embedding"] = df["statement"].apply(
            lambda x: get_embedding(x)
        )

        # check if the output directory exists
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        output_file_path = os.path.join(output_dir, os.path.basename(file_path))
        df.to_csv(output_file_path, index=False)

        logger.info(f"Successfully processed {file_path}")
        return output_file_path
    except Exception as e:
        logger.error(f"Error processing {file_path}: {e}")
        return None

def process_all_csv_files(directory):
    client = Client()
    try:
        while True:
            # make sure the output_dir exists
            if not os.path.exists(output_dir):
                os.makedirs(output_dir, exist_ok=True)
            csv_files = [os.path.join(directory, f) for f in os.listdir(directory) if f.endswith('.csv')]

            csv_files.sort()
            print("# csv_files for processing:", csv_files)
            only_file_name_csv_files = [os.path.basename(f) for f in csv_files]


            # if it exists, get the files names in the directory
            csv_files_embedded = []
            if os.path.exists(output_dir):
                csv_files_embedded = [os.path.join(output_dir, f) for f in os.listdir(output_dir) if f.endswith('.csv')]
                csv_files_embedded.sort()

                only_file_name_csv_files_embedded = [os.path.basename(f) for f in csv_files_embedded]

                diff_csv_files = list(set(only_file_name_csv_files) - set(only_file_name_csv_files_embedded))

                # csv_files = list(set(csv_files) - set(csv_files_embedded))

                # correct element in csv_files which also exists in diff_csv_files
                csv_files = [f for f in csv_files if os.path.basename(f) in diff_csv_files]


                # print("csv_files_embedded:", csv_files_embedded)
                # print("csv_files:", csv_files)
                print("len(csv_files):", len(csv_files))
                print("len(csv_files_embedded):", len(csv_files_embedded))
            else:
                print(f"{output_dir} directory does not exist")

            # ... Checking and printing info about embedded files ...


            if len(csv_files) == 0:
                logger.info("No more files to process.")

                client.close()  # Ensure client is properly closed
                break

            csv_files_batch = csv_files[:15]
            futures = [client.submit(process_csv_dask, csv_file) for csv_file in csv_files_batch]

            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    logger.info(f"Processed file: {result}")
                else:

                    logger.warning("A file was not processed due to an error.")

            time.sleep(10)  # Reduced sleep time since no API rate limits


    except Exception as e:
        logger.error(f"An error occurred during processing: {e}")
    finally:
        client.close()  # Ensure client is properly closed


def main():
    logger.info(f"Starting local embedding generation with model: {embedding_model_name}")
    logger.info(f"Embedding dimension: {embedding_model.get_dimension()}")
    process_all_csv_files(input_dir)


if __name__ == '__main__':
    main()