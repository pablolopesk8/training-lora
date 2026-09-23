from diffusers import StableDiffusionXLPipeline


def validate_prompt_limit(
    pipe: StableDiffusionXLPipeline,
    prompt: str,
) -> None:
    """
    Valida rigorosamente a contagem de tokens nos dois Tokenizers do SDXL.
    Se exceder o limite rígido de 77 tokens, emite alerta e encerra a execução.
    """
    tokens_1 = pipe.tokenizer(prompt)["input_ids"]
    tokens_2 = pipe.tokenizer_2(prompt)["input_ids"]

    len_1 = len(tokens_1)
    len_2 = len(tokens_2)

    limit_1 = pipe.tokenizer.model_max_length
    limit_2 = pipe.tokenizer_2.model_max_length

    print(f"[INFO] Contagem Tokenizer 1 (CLIP L/14): {len_1}/{limit_1} tokens")
    print(f"[INFO] Contagem Tokenizer 2 (OpenCLIP bigG/14): {len_2}/{limit_2} tokens")

    if len_1 > limit_1 or len_2 > limit_2:
        print("\n" + "=" * 60)
        print("[ALERTA CRÍTICO] Limite de tokens excedido!")
        print(f"-> Tokenizer 1: {len_1} tokens (Limite: {limit_1})")
        print(f"-> Tokenizer 2: {len_2} tokens (Limite: {limit_2})")
        print("Ajuste o prompt para remover caracteres/palavras excedentes.")
        print("=" * 60 + "\n")
        raise ValueError("LIMITE DE TOKENS EXCEDIDO")
