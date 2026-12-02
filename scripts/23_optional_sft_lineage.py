#!/usr/bin/env python
from __future__ import annotations
"""Optional 1.5B reasoning-SFT lineage experiment.

Purpose: create C1/C2/C3 checkpoints for mechanism-development analysis. This is NOT
required for Paper 1. Run only after the observational/intervention pipeline is stable.
"""
import argparse
from pathlib import Path


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model-id',default='Qwen/Qwen2.5-Math-1.5B')
    ap.add_argument('--dataset-id',default='open-r1/OpenR1-Math-220k')
    ap.add_argument('--dataset-config',default='default')
    ap.add_argument('--max-samples',type=int,default=5000)
    ap.add_argument('--output-dir',default='artifacts/sft_lineage/C1_5k')
    ap.add_argument('--max-length',type=int,default=4096)
    ap.add_argument('--epochs',type=float,default=1.0)
    ap.add_argument('--lr',type=float,default=2e-5)
    ap.add_argument('--batch-size',type=int,default=1)
    ap.add_argument('--grad-accum',type=int,default=16)
    ap.add_argument('--lora',action='store_true')
    args=ap.parse_args()

    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling

    tok=AutoTokenizer.from_pretrained(args.model_id,trust_remote_code=True)
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(args.model_id,torch_dtype=torch.bfloat16,device_map='auto',trust_remote_code=True)
    if args.lora:
        from peft import LoraConfig, get_peft_model
        lcfg=LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],task_type='CAUSAL_LM')
        model=get_peft_model(model,lcfg)

    ds=load_dataset(args.dataset_id,args.dataset_config,split='train')
    ds=ds.select(range(min(args.max_samples,len(ds))))

    def choose_solution(x):

        gens=x.get('generations') or []
        corr=x.get('correctness_math_verify') or []
        sol=x.get('solution') or ''
        if gens:
            for i,g in enumerate(gens):
                if i < len(corr) and bool(corr[i]): return str(g)
            return str(gens[0])
        return str(sol)

    def encode(x):
        user=f"Please reason step by step, and put your final answer within \\boxed{{}}.\n\nProblem:\n{x['problem']}"
        prompt=tok.apply_chat_template([{'role':'user','content':user}],tokenize=False,add_generation_prompt=True)
        text=prompt+choose_solution(x)+(tok.eos_token or '')
        return tok(text,truncation=True,max_length=args.max_length,add_special_tokens=False)

    ds=ds.map(encode,remove_columns=ds.column_names,num_proc=1)
    collator=DataCollatorForLanguageModeling(tok,mlm=False)
    training_args=TrainingArguments(
        output_dir=args.output_dir,num_train_epochs=args.epochs,learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,gradient_accumulation_steps=args.grad_accum,
        bf16=torch.cuda.is_available(),fp16=False,logging_steps=10,save_strategy='steps',save_steps=500,
        save_total_limit=4,gradient_checkpointing=True,report_to='none',remove_unused_columns=False,
    )
    trainer=Trainer(model=model,args=training_args,train_dataset=ds,data_collator=collator,processing_class=tok)
    trainer.train(); trainer.save_model(args.output_dir); tok.save_pretrained(args.output_dir)
    print('Saved lineage checkpoint ->',args.output_dir)
if __name__=='__main__': main()
