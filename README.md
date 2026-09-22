# Treinamento de LoRA

Projeto para treinar uma LoRA usando Stable Diffusion 1.5, `sd-scripts` e PyTorch com MPS no macOS Apple Silicon.

## Requisitos

- macOS com Apple Silicon e suporte a MPS
- Python 3.11 ou versão compatível com as dependências
- `uv`
- Git
- Espaço em disco para o modelo base e os artefatos do treinamento
- Acesso à internet na primeira execução, para baixar o modelo do Hugging Face

O script de treinamento verifica se o MPS está disponível. Em Macs sem MPS, `train.py` encerra com o erro `MPS não está disponível neste ambiente.`

## Estrutura importante

```text
.
├── train.py
├── requirements.txt
├── sd-scripts/
│   ├── requirements.txt
│   └── train_network.py
├── src/
│   ├── config.toml
│   └── dataset.toml
├── dataset/
│   └── sk_marcy/
└── training_output/
```

A pasta `sd-scripts` deve existir na raiz do projeto e conter `train_network.py`.

## Criar e ativar o ambiente com uv

Na raiz do projeto:

```bash
cd /Users/pablolopes/Documents/source/lora-v2
uv venv --python 3.11
source .venv/bin/activate
```

Se o ambiente já estiver ativado, não é necessário executar `source` novamente.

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
cd /Users/pablolopes/Documents/source/lora-v2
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
python -c "import torch, torchvision, einops, accelerate, diffusers, transformers; print('Dependências OK')"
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
dataset/sk_marcy/1.png
dataset/sk_marcy/1.txt
```

O arquivo `src/dataset.toml` está configurado para:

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
cd /Users/pablolopes/Documents/source/lora-v2
source .venv/bin/activate
python train.py
```

O script:

1. verifica se `sd-scripts/train_network.py` existe;
2. verifica se `src/config.toml` existe;
3. confirma que o MPS está disponível;
4. executa o `train_network.py` usando `accelerate`, quando disponível;
5. salva os resultados em `training_output/`.

Também é possível executar o treinador diretamente para obter um traceback mais curto:

```bash
python sd-scripts/train_network.py --config_file src/config.toml
```

## Saída esperada

Ao terminar, procure o arquivo:

```text
training_output/sk_marcy.safetensors
```

O tempo de treinamento depende do número de imagens, da memória disponível e do modelo baixado.

## Erros comuns

### `ModuleNotFoundError: No module named 'torchvision'`

Instale as dependências no ambiente atualmente ativado:

```bash
uv pip install torchvision
```

Depois confirme:

```bash
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"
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
python sd-scripts/train_network.py --config_file src/config.toml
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
python -c "import torch; print('MPS:', torch.backends.mps.is_available())"
python -c "import torch, torchvision, einops, accelerate, diffusers, transformers; print('Dependências OK')"
```

Treinamento:

```bash
cd /Users/pablolopes/Documents/source/lora-v2
source .venv/bin/activate
python train.py
```
