# -*- coding: utf-8 -*-
"""
Created on Fri Feb 21 16:49:37 2025

@author: 09-4PS-PVEGA
"""

import os
import pandas as pd
from rapidfuzz import fuzz, utils
import pickle
from datetime import datetime
from tqdm import tqdm
import logging
from collections import defaultdict
import numpy as np  

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Constants
PARQUET_FILE = 'DQA_Consolidated_File.parquet'
CHECKPOINT_FILE = 'checkpoint.pkl'
SIMILARITY_THRESHOLD = 75
CHECKPOINT_INTERVAL = 200000
FIELDS = ['LAST_NAME', 'FIRST_NAME', 'MIDDLE_NAME', 'EXT_NAME', 'BIRTHDAY']

def load_parquet_file():
    """Load and validate the Parquet file"""
    if not os.path.exists(PARQUET_FILE):
        logging.error("No existing Parquet file found. Exiting.")
        exit(1)
        
    try:
        df = pd.read_parquet(PARQUET_FILE)
        required_columns = FIELDS + ['CLIENT_STATUS']
        if not all(col in df.columns for col in required_columns):
            missing = [col for col in required_columns if col not in df.columns]
            logging.error(f"Missing columns in Parquet file: {', '.join(missing)}")
            exit(1)
        return df
    except Exception as e:
        logging.error(f"Error loading Parquet file: {str(e)}")
        exit(1)

def normalize_text(text):
    """Normalize text for consistent comparison"""
    return utils.default_process(str(text)) if pd.notna(text) else ""

def create_composite_key(record):
    """Create a hashable key for grouping potential duplicates"""
    return tuple(
        normalize_text(record[field])[:15]  # Truncate to handle long strings
        for field in FIELDS
    )

def get_phonetic_hash(text):
    """Create a phonetic hash using RapidFuzz's token sort ratio"""
    processed = normalize_text(text)
    return fuzz.token_sort_ratio(processed, processed)  # Stable hash for same text

def detailed_comparison(record1, record2):
    """Perform detailed similarity analysis between two records"""
    scores = []
    
    for field in FIELDS:
        text1 = normalize_text(record1[field])
        text2 = normalize_text(record2[field])
        
        if field == 'BIRTHDAY':
            # Special handling for dates
            score = 100 if text1 == text2 else 0
        else:
            score = fuzz.token_sort_ratio(text1, text2, processor=None)
        
        scores.append(score)
    
    exact_match = all(score == 100 for score in scores)
    avg_score = sum(scores) / len(scores)
    
    return exact_match, avg_score

def duplicity_check(df):
    """Optimized duplicity check with grouping and checkpointing, handling n-number of duplicates"""
    # Load or initialize checkpoint
    checkpoint = {
        'processed_groups': set(),
        'duplicates': [],
        'current_group': 0
    }
    
    if os.path.exists(CHECKPOINT_FILE):
        try:
            with open(CHECKPOINT_FILE, 'rb') as f:
                checkpoint = pickle.load(f)
            logging.info(f"Resuming from group {checkpoint['current_group']}")
        except Exception as e:
            logging.error(f"Error loading checkpoint: {str(e)}")

    # Group potential duplicates using composite keys
    logging.info("Grouping potential duplicates...")
    groups = defaultdict(list)
    for idx, record in df.iterrows():
        key = create_composite_key(record)
        groups[key].append(idx)

    # Process groups in sorted order for consistent checkpointing
    group_list = sorted(groups.items(), key=lambda x: x[0])
    total_groups = len(group_list)
    
    for group_idx, (key, indices) in enumerate(group_list[checkpoint['current_group']:], start=checkpoint['current_group']):
        # Skip already processed groups
        if key in checkpoint['processed_groups']:
            continue

        # Compare records within the group
        duplicate_sets = []
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                idx1 = indices[i]
                idx2 = indices[j]
                record1 = df.loc[idx1]
                record2 = df.loc[idx2]

                exact_match, score = detailed_comparison(record1, record2)
                if exact_match or score >= SIMILARITY_THRESHOLD:
                    # Check if either record is already in a duplicate set
                    found = False
                    for dup_set in duplicate_sets:
                        if idx1 in dup_set or idx2 in dup_set:
                            dup_set.update([idx1, idx2])
                            found = True
                            break
                    if not found:
                        duplicate_sets.append(set([idx1, idx2]))

        # Merge overlapping duplicate sets (for triplicates or more)
        merged_duplicates = []
        for dup_set in duplicate_sets:
            merged = False
            for existing in merged_duplicates:
                if dup_set & existing:
                    existing.update(dup_set)
                    merged = True
                    break
            if not merged:
                merged_duplicates.append(dup_set)

        # Add merged duplicates to checkpoint
        for dup_set in merged_duplicates:
            if len(dup_set) >= 2:  # Only consider sets with 2 or more records
                records = [df.loc[idx] for idx in sorted(dup_set)]
                refs = [f"Row {idx + 1}" for idx in sorted(dup_set)]
                checkpoint['duplicates'].append({
                    'Records': records,
                    'Row Reference': " & ".join(refs),
                    'Similar Score': max(
                        detailed_comparison(records[i], records[j])[1]
                        for i in range(len(records))
                        for j in range(i + 1, len(records))
                    )
                })

        # Update checkpoint
        checkpoint['processed_groups'].add(key)
        checkpoint['current_group'] = group_idx + 1
        
        if (group_idx + 1) % CHECKPOINT_INTERVAL == 0:
            try:
                with open(CHECKPOINT_FILE, 'wb') as f:
                    pickle.dump(checkpoint, f)
                logging.info(f"Checkpoint saved at group {group_idx + 1}/{total_groups}")
            except Exception as e:
                logging.error(f"Error saving checkpoint: {str(e)}")

    # Cleanup checkpoint after completion
    if os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)
    
    return checkpoint['duplicates']

def save_results(duplicates):
    """Save results with HH DUP REF assigned only if households share >2 members"""
    if not duplicates:
        logging.info("No duplicates found.")
        return

    try:
        # Prepare the data structure for DataFrame
        processed_data = []
        fields_to_show = FIELDS + ['CLIENT_STATUS']
        additional_status_columns = ['MEMBER_STATUS', 'GRANTEE', 'MONITORED_EDUC']
        additional_columns = ['PROVINCE', 'MUNICIPALITY', 'BARANGAY', 'HH_ID', 'ENTRY_ID']
        
        # Get current year and month for DUP REF prefix
        current_year_month = datetime.now().strftime("%Y%m")  # e.g., "202310"
        
        # Generate data
        for dup_ref, entry in enumerate(duplicates, start=1):
            dup_id = f"DUP{current_year_month}-{dup_ref:04d}"
            records = entry['Records']
            refs = entry['Row Reference']
            score = entry['Similar Score']
            hh_ids = set(record.get('HH_ID', '') for record in records)
            dup_type = 'WITHIN HH' if len(hh_ids) == 1 else 'WITH OTHER HH'
            
            for i, record in enumerate(records):
                row_data = {
                    **{field: record.get(field, '') for field in fields_to_show},
                    'DUP REF': dup_id,
                    'Similar Score': score,
                    'Row Reference': refs,
                    'Record Type': 'Primary' if i == 0 else f'Duplicate {i}',
                    'DUP_TYPE': dup_type
                }
                for col in additional_columns + additional_status_columns:
                    row_data[col] = record.get(col, '')
                processed_data.append(row_data)

        # Create DataFrame
        result_df = pd.DataFrame(processed_data)
        
        # ----------------------------------------------------------
        # NEW: Assign HH DUP REF only if households share >2 members
        # ----------------------------------------------------------
        # Initialize HH DUP REF as empty
        result_df['HH DUP REF'] = np.nan

        # Filter only "WITH OTHER HH" records
        other_hh_mask = result_df['DUP_TYPE'] == 'WITH OTHER HH'

        # Create a unique key for member composition
        result_df.loc[other_hh_mask, 'MEMBER_KEY'] = result_df[other_hh_mask].apply(
            lambda row: '-'.join(sorted([
                str(row['LAST_NAME']).strip().lower(),
                str(row['FIRST_NAME']).strip().lower(),
                str(row['MIDDLE_NAME']).strip().lower(),
                str(row['BIRTHDAY']).strip().lower()
            ])),
            axis=1
        )

        # Build a graph of interconnected households
        from collections import defaultdict
        graph = defaultdict(set)
        member_to_hh = defaultdict(set)

        # Map members to households
        for idx, row in result_df[other_hh_mask].iterrows():
            member_key = row['MEMBER_KEY']
            hh_id = row['HH_ID']
            member_to_hh[member_key].add(hh_id)

        # Create edges between households sharing members
        for member, hhs in member_to_hh.items():
            hhs = list(hhs)
            for i in range(len(hhs)):
                for j in range(i+1, len(hhs)):
                    graph[hhs[i]].add(hhs[j])
                    graph[hhs[j]].add(hhs[i])

        # Find connected components (household clusters)
        visited = set()
        hh_clusters = []
        hh_dup_ref_counter = 1

      

    # Get current year and month for HH DUP REF prefix
        current_year_month = datetime.now().strftime("%Y%m")  # e.g., "202310"

        for hh_id in graph:
            if hh_id not in visited:
                stack = [hh_id]
                cluster = set()
                while stack:
                    current = stack.pop()
                    if current not in visited:
                        visited.add(current)
                        cluster.add(current)
                        stack.extend(graph[current] - visited)
                hh_clusters.append((cluster, f"HH{current_year_month}-{hh_dup_ref_counter:04d}"))
                hh_dup_ref_counter += 1

        # Map HH_ID to HH DUP REF
        hh_dup_ref_mapping = {}
        for cluster, ref in hh_clusters:
            # Check if the cluster has >2 shared members
            shared_members = set()
            for hh_id in cluster:
                shared_members.update(
                    result_df.loc[(result_df['HH_ID'] == hh_id) & other_hh_mask, 'MEMBER_KEY']
                )
            if len(shared_members) > 2:  # Only assign HH DUP REF if >2 shared members
                for hh_id in cluster:
                    hh_dup_ref_mapping[hh_id] = ref

        # Assign HH DUP REF directly to the original DataFrame
        result_df.loc[other_hh_mask, 'HH DUP REF'] = result_df.loc[other_hh_mask, 'HH_ID'].map(hh_dup_ref_mapping)
        
        
        # Sort records
        result_df.sort_values(
            by=['DUP REF', 'HH DUP REF','DUP_TYPE', 'HH_ID', 'Record Type'],
            ascending=[True, True, True, False, False],  # Primary first within same HH_ID
            inplace=True
        )

        # Final column order
        column_order = (
            ['DUP REF', 'Record Type', 'DUP_TYPE', 'HH DUP REF'] + 
            additional_columns + 
            fields_to_show + 
            additional_status_columns + 
            ['Similar Score', 'Row Reference']
        )
        result_df = result_df[column_order]

        # Save to Excel with formatting
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_file = f"DQA_Duplicity_Check_{timestamp}.xlsx"
        
        with pd.ExcelWriter(result_file, engine='xlsxwriter') as writer:
            result_df.to_excel(writer, index=False)
            
            # Get workbook and worksheet objects
            workbook = writer.book
            worksheet = writer.sheets['Sheet1']
            
            # Add formatting
            header_format = workbook.add_format({
                'bold': True,
                'text_wrap': True,
                'valign': 'top',
                'fg_color': '#D7E4BC',
                'border': 1
            })
            
            # Format headers
            for col_num, value in enumerate(result_df.columns.values):
                worksheet.write(0, col_num, value, header_format)
            
            # Set column widths
            worksheet.set_column('A:A', 14)  # DUP REF
            worksheet.set_column('B:B', 14)  # Record Type
            worksheet.set_column('C:C', 14)  # DUP_TYPE
            worksheet.set_column('D:D', 15)  # HH DUP REF
            worksheet.set_column('E:E', 15)  # PROVINCE
            worksheet.set_column('F:F', 18)  # MUNICIPALITY
            worksheet.set_column('G:G', 18)  # BARANGAY
            worksheet.set_column('H:H', 10)  # HH_ID
            worksheet.set_column('I:I', 12)  # ENTRY_ID
            for i, field in enumerate(fields_to_show, start=len(additional_columns) + 4):
                worksheet.set_column(i, i, 20)  # Data fields
            for i, field in enumerate(additional_status_columns, start=len(additional_columns) + len(fields_to_show) + 4):
                worksheet.set_column(i, i, 18)  # Additional status columns
            worksheet.set_column(len(additional_columns) + len(fields_to_show) + len(additional_status_columns) + 4, 
                                len(additional_columns) + len(fields_to_show) + len(additional_status_columns) + 4, 15)  # Similar Score
            worksheet.set_column(len(additional_columns) + len(fields_to_show) + len(additional_status_columns) + 5, 
                                len(additional_columns) + len(fields_to_show) + len(additional_status_columns) + 5, 25)  # Duplicate Reference


        logging.info(f"Results saved to {result_file}")
    except Exception as e:
        logging.error(f"Error: {str(e)}")

def main():
    """Main execution flow"""
    try:
        df = load_parquet_file()
        logging.info(f"Loaded {len(df)} records from Parquet file")
        duplicates = duplicity_check(df)
        save_results(duplicates)
    except KeyboardInterrupt:
        logging.info("Process interrupted by user. Checkpoint saved.")
    except Exception as e:
        logging.error(f"Unexpected error: {str(e)}")

if __name__ == "__main__":
    main()