# AI Character Studio

Projeto local para gerar imagens e comparar LoRAs fornecidas como arquivos `.safetensors`.

A geração e o benchmark usam SDXL com o modelo definido em [config.py](config.py). Os prompts são fornecidos por CSV e não ficam presos a um personagem específico.

## Requisitos

- macOS com Apple Silicon e suporte a MPS
- Python 3.11 ou versão compatível com as dependências
- `uv`
- Git
- Espaço em disco para baixar o modelo base e salvar as imagens geradas
- Acesso à internet na primeira execução, para baixar o modelo do Hugging Face

## Estrutura importante

```text
.
├── benchmark.py
├── config.py
├── generator.py
├── benchmark.py
├── requirements.txt
├── prompts/sk_marcy/prompts.csv
├── tests/test_infrastructure.py
├── utils/
└── lora/
```

## Criar o ambiente

Na raiz do projeto:

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```

Confirme que os comandos usam o ambiente correto:

```bash
which python
which uv
python --version
```

O caminho de `python` deve apontar para `.venv/bin/python`.

## Instalar dependências

```bash
uv pip install -r requirements.txt
```

Na primeira execução, o Diffusers baixa o modelo do Hugging Face. Configure `HF_TOKEN` no `.env` se o repositório do modelo exigir autenticação.

## Prompts genéricos

A geração usa um arquivo CSV fornecido pelo usuário. O formato mínimo é:

```csv
prompt,caption_txt
"descrição visual completa do personagem em inglês","legenda curta para o arquivo .txt"
```

Execute a geração informando o personagem e o CSV:

```bash
uv run python generator.py --character-name meu_personagem --prompts-csv prompts/meu_personagem/prompts.csv --output-dir output/meu_personagem
```

O modelo padrão é `RunDiffusion/Juggernaut-XL-v9`. Para substituir o modelo somente nesta execução, informe `--model-id`:

```bash
uv run python generator.py --model-id organizacao/nome-do-modelo --prompts-csv prompts/meu_personagem/prompts.csv
```

O valor passado não altera `config.py`. Se `--prompts-csv` for omitido, o script usa [prompts/sk_marcy/prompts.csv](prompts/sk_marcy/prompts.csv).

### Validar a geração sem criar imagens

Use `--is-test` (ou `--is_test`) para executar o fluxo de validação sem chamar a inferência da pipeline:

```bash
uv run python generator.py --is_test
```

É possível passar os mesmos parâmetros usados na geração normal:

```bash
uv run python generator.py \
  --model-id organizacao/nome-do-modelo \
  --prompts-csv prompts/meu_personagem/prompts.csv \
  --num-images 5 \
  --is-test
```

O modo de teste lê o CSV, carrega o modelo e valida os limites dos prompts e as dimensões, mas não gera nem salva imagens. A pasta de saída pode ser criada e ficar vazia. O carregamento do modelo pode baixar pesos na primeira execução e consumir memória; os testes automatizados abaixo usam um pipeline simulado e não baixam modelos.

Para executar os testes automatizados do projeto:

```bash
uv run python -m unittest discover -s tests -p 'test_infrastructure.py' -v
```

Para selecionar prompts no benchmark:

```bash
uv run python benchmark.py --character-name meu_personagem --prompts-csv prompts/meu_personagem/prompts.csv --lora-dir lora/meu_personagem --max-prompts 3
```

O diretório informado deve conter arquivos `.safetensors`. O benchmark usa o nome de cada arquivo como identificador do adapter.

O diretório informado deve conter os arquivos `.safetensors` que serão comparados. Eles podem estar em qualquer pasta; o nome de cada arquivo será usado como identificador do adapter.

## Comandos rápidos

Testes locais:

```bash
uv run python -m unittest discover -s tests -p 'test_infrastructure.py' -v
```

Os testes usam prompts e LoRAs fictícias em diretórios temporários. Eles não executam inferência nem baixam modelos.
