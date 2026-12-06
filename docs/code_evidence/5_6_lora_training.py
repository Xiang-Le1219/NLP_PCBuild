def finetune_lora(name, pairs, out_dir, epochs=2, lr=2e-4, batch_size=8,
                  grad_accum=2, r=16, max_len=640, grad_ckpt=False, seed=42):
    """LoRA fine-tune OPT `name` on (prompt, completion) pairs.
    Returns (train_seconds, final_loss)."""
    from transformers import (AutoTokenizer, AutoModelForCausalLM,
                              TrainingArguments, Trainer, set_seed)
    from peft import LoraConfig, get_peft_model
    set_seed(seed)
    if not pairs:
        raise ValueError("No training pairs supplied")
    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(name, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16 if cuda else torch.float32)
    model.to("cuda" if cuda else "cpu")
    model.config.use_cache = False
    if grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, bias="none",
                     target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
                     task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    for p in model.parameters():                      # fp16 base, fp32 adapters
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    ds = _SFTData(tok, pairs, max_len)
    args = TrainingArguments(
        output_dir=out_dir + "_ckpt", per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum, num_train_epochs=epochs,
        learning_rate=lr, lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.05 * epochs * ((len(ds) + batch_size * grad_accum - 1) // (batch_size * grad_accum)))),
        fp16=cuda, logging_steps=20, save_strategy="no", report_to="none",
        remove_unused_columns=False, optim="adamw_torch", seed=seed)
    trainer = Trainer(model=model, args=args, train_dataset=ds,
                      data_collator=_collate(tok.pad_token_id))
    t0 = time.time()
    result = trainer.train()
    secs = time.time() - t0
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    loss = float(result.training_loss)
    del model, trainer
    free()
    return secs, loss
