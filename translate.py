import pandas as pd
from translatepy import Translator
import time
import sys
import argparse

def translate_queries(df):
    translator = Translator()
    translated_queries = []
    successful_translations = 0
    failed_translations = 0

    total_rows = len(df)
    for i, row in df.iterrows():
        language_code = row['language']
        query = str(row['origin_query'])

        if language_code == 'en':
            translated_queries.append(query)
            successful_translations += 1
        else:
            try:
                if i > 0 and i % 10 == 0:
                    time.sleep(0.5)

                result = translator.translate(query, source_language=language_code, destination_language='en')
                translated_text = result.result
                translated_queries.append(translated_text)
                successful_translations += 1

            except Exception as e:
                print(f"Error translating row {i}: {e}", file=sys.stderr)
                translated_queries.append(f"[{language_code}] {query}")
                failed_translations += 1

        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{total_rows} rows...")

    df['origin_query'] = translated_queries
    return df

def main():
    parser = argparse.ArgumentParser(description='Translate queries in a CSV file.')
    parser.add_argument('input_file', help='The input CSV file.')
    parser.add_argument('output_file', help='The output CSV file.')
    args = parser.parse_args()

    try:
        df = pd.read_csv(args.input_file)
        print("Starting translation...")
        df = translate_queries(df)
        df.to_csv(args.output_file, index=False)
        print("Translation complete!")
    except Exception as e:
        print(f"An error occurred: {e}", file=sys.stderr)

if __name__ == "__main__":
    main()
