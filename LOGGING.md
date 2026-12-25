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
- **WARNING on `event=pdf_render_failed error=<class>` and `event=pdf_render_unavailable`**, when a PDF
  cannot be turned into images for a vision tier: what the renderer raised, or that `pypdfium2` is not
  installed. The chain names a failed tier by its exception's class, and from there that is always
  `VisionError`; these two lines say why.
- **The `httpcore` loggers trace each step of a request at DEBUG**, the failed ones with the text of their
  own exception, and those lines are not this package's. A host that turns the root to DEBUG keeps
  `logging.getLogger("httpcore")` above it.
