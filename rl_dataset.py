import torch
from torch.utils.data import Dataset
import json
import logging
import pickle
import os
import numpy as np
import warnings
import platform

# Suppress tree-sitter deprecation warnings
warnings.filterwarnings('ignore', category=FutureWarning, module='tree_sitter')

# On Windows, use spawn for multiprocessing to avoid pickle issues
if platform.system() == 'Windows':
    import multiprocessing
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass  # Already set

from parser import DFG_python, DFG_java, DFG_ruby, DFG_go, DFG_php, DFG_javascript
from parser import (remove_comments_and_docstrings, tree_to_token_index, 
                   index_to_code_token, tree_to_variable_index)
from parser import get_parser_for_language

logger = logging.getLogger(__name__)

# Language parsers setup
dfg_function = {
    'python': DFG_python,
    'java': DFG_java,
    'ruby': DFG_ruby,
    'go': DFG_go,
    'php': DFG_php,
    'javascript': DFG_javascript
}

def load_parsers():
    """Load tree-sitter parsers for different languages"""
    parsers = {}
    for lang in dfg_function:
        try:
            # Use the new parser loader
            parser, language = get_parser_for_language(lang)
            parsers[lang] = [parser, dfg_function[lang]]
        except Exception as e:
            logger.warning(f"Failed to load parser for {lang}: {e}")
    return parsers

# Global variable for worker process parsers
_worker_parsers = None

def _worker_init_fn(worker_id):
    """Initialize parsers in each worker process to avoid pickling issues"""
    global _worker_parsers
    _worker_parsers = load_parsers()
    logger.debug(f"Worker {worker_id}: Initialized parsers")

def _get_worker_parsers():
    """Get parsers for current worker (or main process)"""
    global _worker_parsers
    if _worker_parsers is None:
        _worker_parsers = load_parsers()
    return _worker_parsers

def extract_dataflow(code, parser, lang):
    """Extract dataflow from code using tree-sitter"""
    try:
        code = remove_comments_and_docstrings(code, lang)
    except:
        pass
    
    if lang == "php":
        code = "<?php" + code + "?>"
    
    try:
        tree = parser[0].parse(bytes(code, 'utf8'))
        root_node = tree.root_node
        tokens_index = tree_to_token_index(root_node)
        code = code.split('\n')
        code_tokens = [index_to_code_token(x, code) for x in tokens_index]
        index_to_code = {}
        for idx, (index, code) in enumerate(zip(tokens_index, code_tokens)):
            index_to_code[index] = (idx, code)
        try:
            DFG, _ = parser[1](root_node, index_to_code, {})
        except:
            DFG = []
        DFG = sorted(DFG, key=lambda x: x[1])
        indexs = set()
        for d in DFG:
            if len(d[-1]) != 0:
                indexs.add(d[1])
            for x in d[-1]:
                indexs.add(x)
        new_DFG = []
        for d in DFG:
            if d[1] in indexs:
                new_DFG.append(d)
        dfg = new_DFG
    except:
        dfg = []
    return code_tokens, dfg

class CodeRefinementDataset(Dataset):
    """Dataset for code refinement task with RL support"""
    
    def __init__(self, tokenizer, args, file_path, language='java', mode='train'):
        self.tokenizer = tokenizer
        self.args = args
        self.language = language
        self.mode = mode
        
        # Don't store parsers as instance variable to avoid pickle issues
        # Parsers will be initialized per-worker via worker_init_fn
        
        # Verify language is supported
        parsers = _get_worker_parsers()
        if language not in parsers:
            raise ValueError(f"Language {language} not supported")
        
        # Load data
        self.examples = self.load_data(file_path)
        logger.info(f"Loaded {len(self.examples)} examples for {mode}")
    
    def load_data(self, file_paths):
        """Load data from file paths (can be comma-separated)"""
        examples = []
        
        if isinstance(file_paths, str):
            file_paths = file_paths.split(',')
        
        for file_path in file_paths:
            file_path = file_path.strip()
            if not os.path.exists(file_path):
                logger.warning(f"File not found: {file_path}")
                continue
            
            logger.info(f"Loading data from {file_path}")
            
            if file_path.endswith('.jsonl'):
                examples.extend(self.load_jsonl(file_path))
            elif '.buggy-fixed.buggy' in file_path or file_path.endswith('.buggy'):
                # Handle paired files for refinement (formats: train.buggy-fixed.buggy or train.buggy)
                if '.buggy-fixed.buggy' in file_path:
                    fixed_path = file_path.replace('.buggy-fixed.buggy', '.buggy-fixed.fixed')
                else:
                    fixed_path = file_path.replace('.buggy', '.fixed')
                    
                if os.path.exists(fixed_path):
                    examples.extend(self.load_paired_files(file_path, fixed_path))
                else:
                    logger.warning(f"Fixed file not found: {fixed_path}")
            else:
                # Try to load as text file
                examples.extend(self.load_text_file(file_path))
        
        return examples
    
    def load_jsonl(self, file_path):
        """Load JSONL format data"""
        examples = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_idx, line in enumerate(f):
                try:
                    data = json.loads(line.strip())
                    if 'source' in data and 'target' in data:
                        examples.append({
                            'id': data.get('id', line_idx),
                            'source': data['source'],
                            'target': data['target']
                        })
                    elif 'buggy' in data and 'fixed' in data:
                        examples.append({
                            'id': data.get('id', line_idx),
                            'source': data['buggy'],
                            'target': data['fixed']
                        })
                except Exception as e:
                    logger.warning(f"Error parsing line {line_idx}: {e}")
        return examples
    
    def load_paired_files(self, buggy_path, fixed_path):
        """Load paired buggy/fixed files"""
        examples = []
        with open(buggy_path, 'r', encoding='utf-8') as f_buggy, \
             open(fixed_path, 'r', encoding='utf-8') as f_fixed:
            
            buggy_lines = f_buggy.readlines()
            fixed_lines = f_fixed.readlines()
            
            for idx, (buggy, fixed) in enumerate(zip(buggy_lines, fixed_lines)):
                examples.append({
                    'id': idx,
                    'source': buggy.strip(),
                    'target': fixed.strip()
                })
        return examples
    
    def load_text_file(self, file_path):
        """Load simple text file (assuming source and target alternate)"""
        examples = []
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
            for i in range(0, len(lines), 2):
                if i + 1 < len(lines):
                    examples.append({
                        'id': i // 2,
                        'source': lines[i].strip(),
                        'target': lines[i + 1].strip()
                    })
        return examples
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        return self.convert_example_to_features(example)
    
    def convert_example_to_features(self, example):
        """Convert example to model features with DFG extraction"""
        source = example['source']
        target = example['target']
        
        # Get parsers from worker-specific storage (avoids pickle issues)
        parsers = _get_worker_parsers()
        
        # Extract dataflow for source
        source_tokens, source_dfg = extract_dataflow(
            source, parsers[self.language], self.language
        )
        
        # Tokenize source
        source_tokens = [self.tokenizer.tokenize('@ ' + x)[1:] if idx != 0 
                        else self.tokenizer.tokenize(x) 
                        for idx, x in enumerate(source_tokens)]
        
        ori2cur_pos = {}
        ori2cur_pos[-1] = (0, 0)
        for i in range(len(source_tokens)):
            ori2cur_pos[i] = (ori2cur_pos[i-1][1], 
                              ori2cur_pos[i-1][1] + len(source_tokens[i]))
        
        source_tokens = [y for x in source_tokens for y in x]
        
        # Truncate source
        max_source_length = self.args.max_source_length
        max_dfg_length = getattr(self.args, 'data_flow_length', 64)
        
        source_tokens = source_tokens[:max_source_length + max_dfg_length - 3 - min(len(source_dfg), max_dfg_length)][:512-3]
        source_tokens = [self.tokenizer.cls_token] + source_tokens + [self.tokenizer.sep_token]
        source_ids = self.tokenizer.convert_tokens_to_ids(source_tokens)
        
        # Position indices
        position_idx = [i + self.tokenizer.pad_token_id + 1 for i in range(len(source_tokens))]
        
        # Add DFG
        source_dfg = source_dfg[:max_source_length + max_dfg_length - len(source_tokens)]
        source_tokens += [x[0] for x in source_dfg]
        position_idx += [0 for x in source_dfg]
        source_ids += [self.tokenizer.unk_token_id for x in source_dfg]
        
        # Padding
        padding_length = max_source_length + max_dfg_length - len(source_ids)
        position_idx += [self.tokenizer.pad_token_id] * padding_length
        source_ids += [self.tokenizer.pad_token_id] * padding_length
        
        # Reindex DFG
        reverse_index = {}
        for idx, x in enumerate(source_dfg):
            reverse_index[x[1]] = idx
        for idx, x in enumerate(source_dfg):
            source_dfg[idx] = x[:-1] + ([reverse_index[i] for i in x[-1] if i in reverse_index],)
        
        dfg_to_dfg = [x[-1] for x in source_dfg]
        dfg_to_code = [ori2cur_pos[x[1]] for x in source_dfg]
        length = len([self.tokenizer.cls_token])
        dfg_to_code = [(x[0] + length, x[1] + length) for x in dfg_to_code]
        
        # Create attention mask
        source_mask = [1] * len(source_tokens)
        source_mask += [0] * padding_length
        
        # Create full attention mask for tokens and DFG
        total_length = max_source_length + max_dfg_length
        attn_mask = torch.zeros((total_length, total_length), dtype=torch.bool)
        
        # Number of actual source tokens (before DFG)
        num_source_tokens = len(source_tokens) - len(source_dfg)
        
        # Token to token attention
        for i in range(min(num_source_tokens, total_length)):
            for j in range(min(num_source_tokens, total_length)):
                attn_mask[i][j] = True
        
        # Token to DFG attention
        for i in range(min(num_source_tokens, total_length)):
            for j, (start, end) in enumerate(dfg_to_code):
                dfg_index = num_source_tokens + j
                if dfg_index < total_length and start <= i < end:
                    attn_mask[i][dfg_index] = True
                    attn_mask[dfg_index][i] = True
        
        # DFG to DFG attention
        for i, connections in enumerate(dfg_to_dfg):
            dfg_i = num_source_tokens + i
            if dfg_i < total_length:
                for j in connections:
                    dfg_j = num_source_tokens + j
                    if dfg_j < total_length:
                        attn_mask[dfg_i][dfg_j] = True
        
        # Process target
        target_tokens = self.tokenizer.tokenize(target)[:self.args.max_target_length - 2]
        target_tokens = [self.tokenizer.cls_token] + target_tokens + [self.tokenizer.sep_token]
        target_ids = self.tokenizer.convert_tokens_to_ids(target_tokens)
        target_mask = [1] * len(target_ids)
        
        # Padding for target
        padding_length = self.args.max_target_length - len(target_ids)
        target_ids += [self.tokenizer.pad_token_id] * padding_length
        target_mask += [0] * padding_length
        
        return {
            'source_ids': torch.tensor(source_ids, dtype=torch.long),
            'source_mask': torch.tensor(source_mask, dtype=torch.long),
            'position_idx': torch.tensor(position_idx, dtype=torch.long),
            'attn_mask': attn_mask,
            'target_ids': torch.tensor(target_ids, dtype=torch.long),
            'target_mask': torch.tensor(target_mask, dtype=torch.long),
            'example_id': example['id']
        }

class CodeSearchDataset(Dataset):
    """Dataset for code search task with RL support"""
    
    def __init__(self, tokenizer, args, file_path, language='python', mode='train'):
        self.tokenizer = tokenizer
        self.args = args
        self.language = language
        self.mode = mode
        
        # Load parsers
        self.parsers = load_parsers()
        if language not in self.parsers:
            raise ValueError(f"Language {language} not supported")
        
        # Load data
        self.examples = self.load_data(file_path)
        logger.info(f"Loaded {len(self.examples)} examples for {mode}")
    
    def load_data(self, file_path):
        """Load code search data from JSONL file"""
        examples = []
        
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_idx, line in enumerate(f):
                try:
                    data = json.loads(line.strip())
                    examples.append({
                        'idx': data.get('idx', line_idx),
                        'func': data.get('func', data.get('code', '')),
                        'docstring': data.get('docstring', data.get('nl', ''))
                    })
                except Exception as e:
                    logger.warning(f"Error parsing line {line_idx}: {e}")
        
        return examples
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        return self.convert_example_to_features(example)
    
    def convert_example_to_features(self, example):
        """Convert code search example to features"""
        # Similar to refinement but for code search task
        # This would be implemented based on the specific code search format
        pass

def create_data_loader(dataset, args, mode='train'):
    """Create data loader for training/evaluation"""
    import platform
    
    if mode == 'train':
        sampler = torch.utils.data.RandomSampler(dataset)
        batch_size = args.train_batch_size
    else:
        sampler = torch.utils.data.SequentialSampler(dataset)
        batch_size = args.eval_batch_size
    
    # Optimize data loading for better GPU utilization
    # Use multiple workers for parallel data loading (CPU preprocessing)
    num_workers = getattr(args, 'num_workers', 4)
    
    # Windows fix: Use 0 workers to avoid pickle issues with Trainer object
    if platform.system() == 'Windows':
        # CRITICAL FIX: Set to 0 on Windows to avoid multiprocessing pickle errors
        # The error occurs because the DataLoader tries to pickle objects that contain
        # the Trainer, which has lambda functions and other unpicklable attributes
        num_workers = 0
        logger.info(f"Windows detected: Using num_workers={num_workers} (main thread only) for {mode} dataloader")
        logger.info("This avoids pickle errors with multiprocessing on Windows")
    
    data_loader = torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,  # Keep workers alive between epochs
        prefetch_factor=2 if num_workers > 0 else None,  # Prefetch 2 batches per worker
        worker_init_fn=_worker_init_fn if num_workers > 0 else None  # Initialize parsers in each worker
    )
    
    return data_loader

# Create small dataset for quick testing
def create_small_dataset(input_file, output_file, size=100):
    """Create a smaller version of the dataset for quick testing (handles paired files)"""
    import random
    
    logger.info(f"Creating small dataset with {size} examples from {input_file}")
    
    # Check if this is a paired file (buggy/fixed format like train.buggy-fixed.buggy)
    if '.buggy-fixed.buggy' in input_file:
        # Handle paired buggy/fixed files
        buggy_file = input_file
        fixed_file = input_file.replace('.buggy-fixed.buggy', '.buggy-fixed.fixed')
        
        if not os.path.exists(fixed_file):
            logger.error(f"Fixed file not found: {fixed_file}")
            raise FileNotFoundError(f"Fixed file not found: {fixed_file}")
        
        with open(buggy_file, 'r', encoding='utf-8') as f:
            buggy_lines = f.readlines()
        with open(fixed_file, 'r', encoding='utf-8') as f:
            fixed_lines = f.readlines()
        
        # Sample same indices from both files
        if len(buggy_lines) > size:
            indices = random.sample(range(len(buggy_lines)), size)
            sampled_buggy = [buggy_lines[i] for i in sorted(indices)]
            sampled_fixed = [fixed_lines[i] for i in sorted(indices)]
        else:
            sampled_buggy = buggy_lines
            sampled_fixed = fixed_lines
        
        # Create output directory if needed
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        # Write buggy file
        with open(output_file, 'w', encoding='utf-8') as f:
            f.writelines(sampled_buggy)
        
        # Write fixed file  
        fixed_output = output_file.replace('.buggy-fixed.buggy', '.buggy-fixed.fixed')
        if '.buggy-fixed.buggy' not in output_file:
            # Fallback for different naming
            fixed_output = output_file.replace('.buggy', '.fixed')
        with open(fixed_output, 'w', encoding='utf-8') as f:
            f.writelines(sampled_fixed)
        
        logger.info(f"Small dataset created: {output_file} and {fixed_output} ({len(sampled_buggy)} examples)")
        return output_file
    else:
        # Handle single file
        with open(input_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        # Sample random lines if dataset is larger
        if len(lines) > size:
            sampled_lines = random.sample(lines, size)
        else:
            sampled_lines = lines
        
        # Create output directory if needed
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.writelines(sampled_lines)
        
        logger.info(f"Small dataset created: {output_file} ({len(sampled_lines)} examples)")
        return output_file

# Utility functions for CodeBLEU computation
def compute_bleu(references, hypothesis):
    """Compute BLEU score"""
    from bleu import compute_bleu as bleu_compute
    return bleu_compute([references], [hypothesis], max_order=4, smooth=False)[0] * 100

def evaluate_predictions(predictions, references, tokenizer):
    """Evaluate predictions using various metrics"""
    bleu_scores = []
    exact_matches = 0
    
    for pred, ref in zip(predictions, references):
        # Convert token IDs to strings
        if isinstance(pred, list) and len(pred) > 0 and isinstance(pred[0], (int, np.integer)):
            # List of token IDs
            pred_str = tokenizer.decode(pred, skip_special_tokens=True)
        elif torch.is_tensor(pred):
            pred_str = tokenizer.decode(pred.tolist(), skip_special_tokens=True)
        else:
            pred_str = str(pred)
            
        if isinstance(ref, list) and len(ref) > 0 and isinstance(ref[0], (int, np.integer)):
            # List of token IDs
            ref_str = tokenizer.decode(ref, skip_special_tokens=True)
        elif torch.is_tensor(ref):
            ref_str = tokenizer.decode(ref.tolist(), skip_special_tokens=True)
        else:
            ref_str = str(ref)
        
        # BLEU score
        try:
            ref_tokens = ref_str.split()
            pred_tokens = pred_str.split()
            bleu_score = compute_bleu([ref_tokens], pred_tokens)
            bleu_scores.append(bleu_score)
        except Exception as e:
            logger.warning(f"Error computing BLEU: {e}")
            bleu_scores.append(0.0)
        
        # Exact match
        if pred_str.strip() == ref_str.strip():
            exact_matches += 1
    
    return {
        'bleu': sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0.0,
        'exact_match': exact_matches / len(predictions) if predictions else 0.0,
        'count': len(predictions)
    }
