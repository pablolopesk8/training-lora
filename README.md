# AI Character Studio

Projeto local para preparar datasets, treinar LoRAs e gerar ou comparar imagens de personagens no macOS Apple Silicon.

O treinamento usa Stable Diffusion 1.5 com `sd-scripts` e PyTorch MPS. A geração e o benchmark usam SDXL com o modelo definido em [config.py](config.py). Os prompts são fornecidos por CSV e não ficam presos a um personagem específico.

## Requisitos

- macOS com Apple Silicon e suporte a MPS
- Python 3.11 ou versão compatível com as dependências
- `uv`
- Git
- Espaço em disco para o modelo base e os artefatos do treinamento
- Acesso à internet na primeira execução, para baixar o modelo do Hugging Face

## Estrutura importante

```text
.
├── benchmark.py
├── config.py
├── crop.py
├── dataset_preparer.py
├── generator.py
├── train.py
├── requirements.txt
├── src/
│   ├── config.toml
│   └── dataset.toml
├── dataset/
│   ├── sk_marcy/
│   └── sk_marcy_prepared/
├── prompts/sk_marcy/prompts.csv
├── tests/test_infrastructure.py
├── utils/
└── lora/
```

A pasta `sd-scripts/` é externa ao repositório atual e precisa ser clonada antes do treino.

A pasta `sd-scripts` deve existir na raiz do projeto e conter `train_network.py`.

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

## Clonar o sd-scripts

Na raiz do projeto, clone o repositório do treinador:

```bash
git clone https://github.com/kohya-ss/sd-scripts.git
```

Ao final, o arquivo `sd-scripts/train_network.py` deve existir.

## Instalar dependências

Existem dois arquivos de dependências:

- `requirements.txt`: dependências do projeto
- `sd-scripts/requirements.txt`: dependências do treinador, incluindo `einops`, `voluptuous`, `toml` e `imagesize`

Instale ambos no mesmo ambiente virtual. O arquivo do `sd-scripts` deve ser instalado a partir da própria pasta porque contém `-e .`:

```bash
cd /Users/pablolopes/Documents/source/lora-v2/sd-scripts
uv pip install -r requirements.txt

cd ..
uv pip install -r requirements.txt
```

Teste os módulos principais:

```bash
uv run python -c "import torch, torchvision, einops, accelerate, diffusers, transformers; print('Dependências OK')"
```

### Problema com bitsandbytes no macOS

`bitsandbytes` pode não instalar ou não funcionar em algumas configurações do macOS. O projeto usa `AdamW`, portanto ele não é necessário para a configuração atual.

Se a instalação do `sd-scripts` falhar nesse pacote, instale o restante assim:

```bash
cd /Users/pablolopes/Documents/source/lora-v2/sd-scripts
grep -v '^bitsandbytes$' requirements.txt > /tmp/sd-requirements-macos.txt
uv pip install -r /tmp/sd-requirements-macos.txt
cd ..
```

## Configurar o Accelerate

Com o ambiente ativado, execute:

```bash
accelerate config
```

Para este projeto, escolha as opções equivalentes a:

- máquina local (`This machine`)
- sem treinamento distribuído
- `1` processo
- `1` máquina
- mixed precision: `no`
- dynamo backend: `no`

O warning informando que `num_processes`, `num_machines`, `mixed_precision` ou `dynamo_backend` receberam valores padrão não interrompe o treinamento. Ele pode ser removido configurando o `accelerate` com o comando acima.

## Preparar o dataset

Cada imagem deve ter uma legenda correspondente com o mesmo nome-base:

```text
dataset/meu_personagem/1.png
dataset/meu_personagem/1.txt
```

Normalize o dataset antes do treino:

```bash
uv run python dataset_preparer.py --input-dir dataset/meu_personagem --output-dir dataset/meu_personagem_prepared --resolution 1024
```

Ajuste `image_dir` em [src/dataset.toml](src/dataset.toml) para o diretório preparado e use `class_tokens` somente se o dataset tiver um token de ativação específico.

O arquivo `src/dataset.toml` atualmente usa `dataset/sk_marcy_prepared` e está configurado para:

- resolução de `512`
- batch size `1`
- cinco repetições por imagem
- legendas com extensão `.txt`
- token de classe `sk_marcy`

Verifique se todas as imagens possuem seus respectivos arquivos `.txt`.

## Configuração do treinamento

O arquivo [src/config.toml](src/config.toml) define:

- modelo base: `runwayml/stable-diffusion-v1-5`
- dataset: `src/dataset.toml`
- saída: `training_output/sk_marcy.safetensors`
- 10 épocas
- otimizador `AdamW`
- LoRA com dimensão `16` e alpha `8`
- mixed precision desativado

O caminho `dataset_config` deve permanecer como `src/dataset.toml` quando o treinamento for iniciado pela raiz do projeto. Caminhos relativos são resolvidos a partir do diretório de execução.

## Executar o treinamento

Com o ambiente ativado e estando na raiz:

```bash
uv run python train.py
```

O script:

1. verifica se `sd-scripts/train_network.py` existe;
2. verifica se `src/config.toml` existe;
3. confirma que o MPS está disponível;
4. executa o `train_network.py` usando `accelerate`, quando disponível;
5. salva os resultados em `training_output/`.

Também é possível executar o treinador diretamente para obter um traceback mais curto:

```bash
uv run python sd-scripts/train_network.py --config_file src/config.toml
```

## Saída esperada

Ao terminar, procure o arquivo:

```text
training_output/sk_marcy.safetensors
```

O tempo de treinamento depende do número de imagens, da memória disponível e do modelo baixado.

Este checkout não inclui `sd-scripts/`; clone o repositório seguindo a seção de instalação antes de treinar.

## Erros comuns

### `ModuleNotFoundError: No module named 'torchvision'`

Instale as dependências no ambiente atualmente ativado:

```bash
uv pip install torchvision
```

Depois confirme:

```bash
uv run python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"
```

### `ModuleNotFoundError: No module named 'einops'`

Instale as dependências do `sd-scripts` a partir da pasta correta:

```bash
cd /Users/pablolopes/Documents/source/lora-v2/sd-scripts
uv pip install -r requirements.txt
cd ..
```

### `CalledProcessError` ou `exit status 1`

Esse erro é apenas o resumo emitido pelo `accelerate`. A causa real aparece algumas linhas antes no terminal. Execute diretamente para visualizar o primeiro erro:

```bash
uv run python sd-scripts/train_network.py --config_file src/config.toml
```

Procure a primeira ocorrência de `Error`, `FileNotFoundError`, `ModuleNotFoundError`, `ValueError` ou `OSError`.

### `No such file or directory` para dataset ou configuração

Confirme que está na raiz do projeto:

```bash
pwd
ls src/config.toml src/dataset.toml dataset/sk_marcy
```

O comando deve ser executado a partir de:

```text
/Users/pablolopes/Documents/source/lora-v2
```

### Modelo não encontrado ou erro de download

A configuração usa o modelo `runwayml/stable-diffusion-v1-5`. Verifique a conexão e, caso o repositório exija autenticação, configure o acesso ao Hugging Face antes de executar o treino.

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

O arquivo [prompts/sk_marcy/prompts.csv](prompts/sk_marcy/prompts.csv) é mantido como exemplo dos dados atuais. Ele não é carregado automaticamente por nome ou personagem.

Para selecionar prompts no benchmark:

```bash
uv run python benchmark.py --character-name meu_personagem --prompts-csv prompts/meu_personagem/prompts.csv --lora-dir lora/meu_personagem --max-prompts 3
```

O diretório informado deve conter arquivos `.safetensors`. O benchmark usa o nome de cada arquivo como identificador do adapter.

O diretório `lora/sk_marcy` deste checkout não contém checkpoints. Informe o diretório onde os arquivos treinados foram salvos.

## Comandos rápidos

Instalação completa:

```bash
cd /Users/pablolopes/Documents/source/lora-v2/sd-scripts
uv pip install -r requirements.txt
cd ..
uv pip install -r requirements.txt
```

Verificação do ambiente:

```bash
uv run python -c "import torch; print('MPS:', torch.backends.mps.is_available())"
uv run python -c "import torch, torchvision, einops, accelerate, diffusers, transformers; print('Dependências OK')"
```

Treinamento:

```bash
uv run python train.py
```

Testes locais:

```bash
uv run python -m unittest tests/test_infrastructure.py
```

Os testes usam prompts, imagens e LoRAs fictícias em diretórios temporários. Eles não iniciam geração, benchmark ou treinamento real.
