# Logging — convenção desta lib

Esta biblioteca **emite** logs; o **host configura** (handlers, formato, nível,
contexto de tenant). Regras:

1. Use `logging.getLogger(__name__)` no topo do módulo. Nada de handlers,
   formatters, `basicConfig` ou um `get_logger` próprio.
2. Mensagem = só o fato de domínio, em `key=value`, sempre lazy:
   `logger.info("event=transcribe_done provider=%s audio_ms=%d", p, ms)`.
   NÃO coloque tenant_id / timestamp / channel na mensagem — o host injeta
   via contextvars + Filter no root logger (carimbado em todo LogRecord).
3. Níveis:
   - **ERROR**  → nunca aqui; erro fatal vira exceção e propaga (host loga ERROR).
   - **WARNING**→ condição recuperada/tratada (fallback, parse coercion, verify falho).
   - **INFO**   → marco caro e raro; NÃO happy-path por request.
   - **DEBUG**  → trace de fidelidade total (chunking/parâmetros). DEV-ONLY,
                  jamais ligado em produção multi-tenant. Redija secrets (apikey).
4. Controle de nível é por pacote: `logging.getLogger("cogno_vox").setLevel(...)`.

O host anexa o handler (TenantFilter + JsonFormatter) ao root logger real;
veja `cogno/core/logging.py` no host como referência.

## Nota específica do cogno-vox

- **WARNING** quando o provedor/motor local falha e aciona o fallback na nuvem
  (STT: provedor local → cloud; TTS: Kokoro → cloud).
- **INFO** no marco concluído (transcrição: duração/provedor; síntese: bytes).
- **DEBUG** em chunking de texto e parâmetros de requisição. O áudio e a
  transcrição são conteúdo de usuário → DEBUG apenas (dev-only).
- **A failure is `error=<class> status=<code|none>`, on every line that reports one** (`event=tier_failed`,
  `vision … failed`). An exception of the HTTP client or of a provider SDK may quote the request it is
  about, and the request carries the caller's API key, so its text is never in a line of this package, nor
  in a message it raises: `cogno_vox.failure` is the one definition of what a failure says. The failures
  that are not a call (an encoder, a video, the speech server's `event=dia_generate_failed`) go by the class
  alone.
- **`error=CredentialError` is a tier whose API key no request can carry**, refused before there is a request
  (`cogno_vox.credential`). Nothing was sent, so the client's own loggers have no failed request to describe.
- **WARNING on `event=pdf_render_failed error=<class>` and `event=pdf_render_unavailable`**, when a PDF
  cannot be turned into images for a vision tier: what the renderer raised, or that `pypdfium2` is not
  installed. The chain names a failed tier by its exception's class, and from there that is always
  `VisionError`; these two lines say why.
- **The `httpcore` loggers trace each step of a request at DEBUG**, the failed ones with the text of their
  own exception, and those lines are not this package's. A tier of your own that builds its own headers reads
  its key with `header_credential` first, for the same reason. A host that turns the root to DEBUG keeps
  `logging.getLogger("httpcore")` above it.

## Eventos do `cogno_vox.mixing`

| Evento | Nível | Quando |
|---|---|---|
| `mix_degraded` | WARNING | `mix_music` devolveu a voz sem a música |
| `voice_filter_degraded` | WARNING | `apply_voice_filter` devolveu a voz sem o filtro |
| `clip_join_failed` | WARNING | `join_clips` não montou o clipe e levanta `JoinError` |

Cada linha leva `reason` (uma de `MIX_REASONS`) e `detail`: `exit:<código>`, a classe da exceção, `cancelled`
quando quem chamou desistiu, `clip:<n>` para o trecho da junção que não se consegue ler (o primeiro é 0), ou
`-`. Nunca um caminho, um byte do áudio ou o que a ferramenta escreveu. Sem música ou sem filtro pedido, não
há linha.

## Eventos do `cogno_vox.media`

| Evento | Nível | Quando |
|---|---|---|
| `voice_note_refused` | INFO | não há motor para o áudio recebido; `reason` é `not_in_plan` ou `not_configured` |
| `voice_gender_not_honoured` | WARNING | o motor (`engine`) não tem voz para o gênero da persona |
| `voice_gender_unread` | WARNING | quem hospeda não soube dizer o gênero; fala a voz do idioma |
| `delivery_ignored` | WARNING | a entonação pedida não se lê; uma vez por tipo (`names`, `others`) |
| `speech_failed` | WARNING | nenhum motor falou a resposta, que segue como texto (`error`, `status`) |
| `media_usage_lost` | WARNING | `on_usage` falhou: a chamada foi feita e não está no livro (`kind`, `error`) |
| `vision_choice_read_as_local` | INFO | a escolha foi lida como modelo local; `shape` é `ollama_prefix` ou `bare_name`, `count` é do processo |
| `vision_armed` | INFO | o modelo de visão respondeu no arranque |
| `vision_disarmed` | WARNING | não respondeu: imagens não se leem até subir o modelo e reiniciar |
| `vision_refused` | INFO | o modelo se recusou a descrever a imagem (`provider`) |

Nenhuma linha leva a empresa, a pessoa, o texto, o endereço, o nome do modelo ou o valor de uma escolha.
