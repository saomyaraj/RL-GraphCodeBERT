# RL-Enhanced GraphCodeBERT - Automated Experiment Runner
# This script runs all experiments and compares results with baseline

import os
import json
import subprocess
import time
import csv
from datetime import datetime
import argparse

class ExperimentRunner:
    """Automated experiment runner for RL-enhanced GraphCodeBERT"""
    
    def __init__(self, base_dir="d:/Codes/Deep Learning/Projects/CodeBERT/FineTune_GraphCodeBERT"):
        self.base_dir = base_dir
        self.results_dir = os.path.join(base_dir, "results")
        self.experiments = []
        
        # Create results directory
        os.makedirs(self.results_dir, exist_ok=True)
        
        # GraphCodeBERT paper baseline results
        self.baseline_results = {
            'refinement_small': {'bleu': 80.02, 'exact_match': 17.3},
            'refinement_medium': {'bleu': 91.31, 'exact_match': None},
            'translation': {'bleu': 80.58, 'exact_match': None},
            'clonedetection': {'f1': 95.0, 'precision': None, 'recall': None},
            'codesearch': {'mrr': 71.3, 'ndcg': None}
        }
    
    def run_experiment(self, name, command, description):
        """Run a single experiment"""
        print("=" * 80)
        print(f"EXPERIMENT: {name}")
        print(f"Description: {description}")
        print(f"Command: {command}")
        print("=" * 80)
        
        start_time = time.time()
        
        # Run command
        try:
            result = subprocess.run(
                command,
                shell=True,
                cwd=self.base_dir,
                capture_output=True,
                text=True,
                timeout=None
            )
            
            end_time = time.time()
            duration = end_time - start_time
            
            experiment_info = {
                'name': name,
                'description': description,
                'command': command,
                'start_time': datetime.fromtimestamp(start_time).isoformat(),
                'end_time': datetime.fromtimestamp(end_time).isoformat(),
                'duration_seconds': duration,
                'duration_hours': duration / 3600,
                'success': result.returncode == 0,
                'stdout': result.stdout,
                'stderr': result.stderr
            }
            
            self.experiments.append(experiment_info)
            
            if result.returncode == 0:
                print(f"\n✅ Experiment '{name}' completed successfully!")
                print(f"Duration: {duration/3600:.2f} hours")
            else:
                print(f"\n❌ Experiment '{name}' failed!")
                print(f"Error: {result.stderr}")
            
            return experiment_info
            
        except Exception as e:
            print(f"\n❌ Experiment '{name}' failed with exception: {e}")
            return None
    
    def extract_results(self, output_dir, task_name):
        """Extract evaluation results from training output"""
        results = {}
        
        # Try to load training config
        config_path = os.path.join(output_dir, 'training_config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                results['config'] = json.load(f)
        
        # Look for best checkpoint
        best_checkpoint = os.path.join(output_dir, 'checkpoint-best-bleu')
        if os.path.exists(best_checkpoint):
            results['best_checkpoint'] = best_checkpoint
            
            # Try to load evaluation results
            eval_file = os.path.join(best_checkpoint, 'eval_results.json')
            if os.path.exists(eval_file):
                with open(eval_file, 'r') as f:
                    results['eval_metrics'] = json.load(f)
        
        # Look for CSV results log
        csv_path = os.path.join(output_dir, 'training_results.csv')
        if os.path.exists(csv_path):
            with open(csv_path, 'r') as f:
                reader = csv.DictReader(f)
                results['training_history'] = list(reader)
        
        # Save extracted results
        results_file = os.path.join(output_dir, 'extracted_results.json')
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        return results
    
    def compare_with_baseline(self, task_name, your_results):
        """Compare your results with GraphCodeBERT paper baseline"""
        if task_name not in self.baseline_results:
            print(f"No baseline available for task: {task_name}")
            return
        
        baseline = self.baseline_results[task_name]
        
        print("\n" + "=" * 80)
        print(f"COMPARISON: {task_name}")
        print("=" * 80)
        
        # Compare BLEU if available
        if 'bleu' in baseline and 'eval_bleu' in your_results:
            baseline_bleu = baseline['bleu']
            your_bleu = your_results['eval_bleu']
            improvement = your_bleu - baseline_bleu
            
            print(f"\nBLEU Score:")
            print(f"  GraphCodeBERT (Paper): {baseline_bleu:.2f}")
            print(f"  RL-Enhanced (Yours):   {your_bleu:.2f}")
            print(f"  Improvement:           {improvement:+.2f} ({improvement/baseline_bleu*100:+.2f}%)")
        
        # Compare Exact Match if available
        if 'exact_match' in baseline and baseline['exact_match'] and 'eval_exact_match' in your_results:
            baseline_em = baseline['exact_match']
            your_em = your_results['eval_exact_match'] * 100  # Convert to percentage
            improvement = your_em - baseline_em
            
            print(f"\nExact Match:")
            print(f"  GraphCodeBERT (Paper): {baseline_em:.2f}%")
            print(f"  RL-Enhanced (Yours):   {your_em:.2f}%")
            print(f"  Improvement:           {improvement:+.2f}%")
        
        # Compare F1 for classification tasks
        if 'f1' in baseline and 'eval_f1' in your_results:
            baseline_f1 = baseline['f1']
            your_f1 = your_results['eval_f1']
            improvement = your_f1 - baseline_f1
            
            print(f"\nF1 Score:")
            print(f"  GraphCodeBERT (Paper): {baseline_f1:.2f}")
            print(f"  RL-Enhanced (Yours):   {your_f1:.2f}")
            print(f"  Improvement:           {improvement:+.2f}")
        
        print("=" * 80)
    
    def generate_report(self, report_path=None):
        """Generate comprehensive experiment report"""
        if report_path is None:
            report_path = os.path.join(self.results_dir, 'experiment_report.md')
        
        with open(report_path, 'w') as f:
            f.write("# RL-Enhanced GraphCodeBERT - Experiment Report\n\n")
            f.write(f"Generated: {datetime.now().isoformat()}\n\n")
            
            f.write("## Experiments Run\n\n")
            for exp in self.experiments:
                f.write(f"### {exp['name']}\n\n")
                f.write(f"- **Description**: {exp['description']}\n")
                f.write(f"- **Start Time**: {exp['start_time']}\n")
                f.write(f"- **Duration**: {exp['duration_hours']:.2f} hours\n")
                f.write(f"- **Success**: {'✅' if exp['success'] else '❌'}\n\n")
            
            f.write("## Results Summary\n\n")
            f.write("| Task | Baseline (Paper) | RL-Enhanced (Yours) | Improvement |\n")
            f.write("|------|------------------|---------------------|-------------|\n")
            
            # Add results for each task (to be filled after experiments)
            f.write("\n## Detailed Results\n\n")
            f.write("See individual experiment folders for detailed results.\n")
        
        print(f"\n📊 Report generated: {report_path}")
        return report_path

def main():
    parser = argparse.ArgumentParser(description='Run RL-enhanced GraphCodeBERT experiments')
    parser.add_argument('--mode', type=str, default='quick_test',
                       choices=['quick_test', 'small_experiment', 'full_training', 'all'],
                       help='Experiment mode')
    parser.add_argument('--task', type=str, default='refinement',
                       choices=['refinement', 'translation', 'clonedetection', 'codesearch'],
                       help='Task to train')
    parser.add_argument('--skip_baseline', action='store_true',
                       help='Skip baseline training')
    
    args = parser.parse_args()
    
    runner = ExperimentRunner()
    
    print("🚀 RL-Enhanced GraphCodeBERT Experiment Runner")
    print("=" * 80)
    
    # Define experiments based on mode
    if args.mode == 'quick_test':
        print("Running QUICK TEST mode (100 samples, ~5 minutes)")
        
        # Quick test with RL
        runner.run_experiment(
            name='quick_test_rl',
            command='''python rl_train_complete.py \
                --model_name_or_path microsoft/graphcodebert-base \
                --train_filename refinement/data/small/train.buggy-fixed.buggy \
                --dev_filename refinement/data/small/valid.buggy-fixed.buggy \
                --output_dir ./results/quick_test_rl \
                --language java \
                --do_train --do_eval \
                --create_small_dataset --small_dataset_size 100 \
                --use_rl \
                --train_batch_size 2 \
                --num_train_epochs 2 \
                --rl_start_epoch 1 \
                --max_source_length 128 \
                --max_target_length 64 \
                --beam_size 3 \
                --warmup_steps 10 \
                --eval_steps 50''',
            description='Quick sanity check with 100 samples and 2 epochs'
        )
        
        # Extract and display results
        results = runner.extract_results('./results/quick_test_rl', 'refinement_small')
        if 'eval_metrics' in results:
            print("\n✅ Quick Test Results:")
            print(json.dumps(results['eval_metrics'], indent=2))
    
    elif args.mode == 'small_experiment':
        print("Running SMALL EXPERIMENT mode (5000 samples, ~2-3 hours)")
        
        # RL-enhanced training
        runner.run_experiment(
            name='small_experiment_rl',
            command='''python rl_train_complete.py \
                --model_name_or_path microsoft/graphcodebert-base \
                --train_filename refinement/data/small/train.buggy-fixed.buggy \
                --dev_filename refinement/data/small/valid.buggy-fixed.buggy \
                --test_filename refinement/data/small/test.buggy-fixed.buggy \
                --output_dir ./results/refinement_rl_5k \
                --language java \
                --do_train --do_eval \
                --create_small_dataset --small_dataset_size 5000 \
                --use_rl \
                --train_batch_size 8 \
                --eval_batch_size 16 \
                --num_train_epochs 10 \
                --rl_start_epoch 3 \
                --learning_rate 5e-5 \
                --rl_learning_rate 1e-5 \
                --save_steps 500 \
                --eval_steps 500 \
                --early_stopping_patience 3''',
            description='Small-scale experiment with 5000 samples'
        )
        
        # Baseline training (if not skipped)
        if not args.skip_baseline:
            runner.run_experiment(
                name='small_experiment_baseline',
                command='''python rl_train_complete.py \
                    --model_name_or_path microsoft/graphcodebert-base \
                    --train_filename refinement/data/small/train.buggy-fixed.buggy \
                    --dev_filename refinement/data/small/valid.buggy-fixed.buggy \
                    --test_filename refinement/data/small/test.buggy-fixed.buggy \
                    --output_dir ./results/refinement_baseline_5k \
                    --language java \
                    --do_train --do_eval \
                    --create_small_dataset --small_dataset_size 5000 \
                    --train_batch_size 8 \
                    --eval_batch_size 16 \
                    --num_train_epochs 10 \
                    --learning_rate 5e-5 \
                    --save_steps 500 \
                    --eval_steps 500''',
                description='Baseline GraphCodeBERT with 5000 samples (no RL)'
            )
        
        # Compare results
        rl_results = runner.extract_results('./results/refinement_rl_5k', 'refinement_small')
        if 'eval_metrics' in rl_results:
            runner.compare_with_baseline('refinement_small', rl_results['eval_metrics'])
    
    elif args.mode == 'full_training':
        print("Running FULL TRAINING mode (46K samples, ~8-10 hours)")
        
        # Full RL-enhanced training
        runner.run_experiment(
            name='full_training_rl_small',
            command='''python rl_train_complete.py \
                --model_name_or_path microsoft/graphcodebert-base \
                --train_filename refinement/data/small/train.buggy-fixed.buggy \
                --dev_filename refinement/data/small/valid.buggy-fixed.buggy \
                --test_filename refinement/data/small/test.buggy-fixed.buggy \
                --output_dir ./results/refinement_rl_full \
                --language java \
                --do_train --do_eval --do_test \
                --use_rl \
                --max_source_length 320 \
                --max_target_length 256 \
                --beam_size 10 \
                --train_batch_size 8 \
                --eval_batch_size 16 \
                --learning_rate 5e-5 \
                --rl_learning_rate 1e-5 \
                --num_train_epochs 30 \
                --rl_start_epoch 5 \
                --warmup_steps 1000 \
                --save_steps 2000 \
                --eval_steps 2000 \
                --early_stopping_patience 5''',
            description='Full training on 46,680 samples with RL enhancement'
        )
        
        # Extract and compare results
        rl_results = runner.extract_results('./results/refinement_rl_full', 'refinement_small')
        if 'eval_metrics' in rl_results:
            runner.compare_with_baseline('refinement_small', rl_results['eval_metrics'])
    
    # Generate final report
    runner.generate_report()
    
    print("\n" + "=" * 80)
    print("🎉 All experiments completed!")
    print(f"📊 Results saved in: {runner.results_dir}")
    print(f"📄 Report available at: {os.path.join(runner.results_dir, 'experiment_report.md')}")
    print("=" * 80)

if __name__ == '__main__':
    main()