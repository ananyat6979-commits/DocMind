"""API entry point with socket-peer identity preserved for IP quotas."""
import argparse

# Loading the models can keep a process from answering its supervisor for several
# seconds. With the default limit of five, a slow disk gets it killed and restarted.
SUPERVISOR_TIMEOUT_SECONDS = 60
# Clients and load balancers reuse a connection that has been idle. If this side closes it
# just then, the question on its way is lost. So this side must wait longer than they do.
# A load balancer often keeps one for a minute, and Uvicorn's default is five seconds.
IDLE_CONNECTION_SECONDS = 300


def ready_app():
    """The API, once this process has loaded its models. Otherwise the first question waits for them."""
    from docmind.api.main import app
    from docmind.embeddings import embed_query
    from docmind.language import language_info, short_foreign_prose
    text="Load every model before the first question."
    for use in (language_info,short_foreign_prose,embed_query):use(text)
    return app


def main():
    import uvicorn
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',default='127.0.0.1');parser.add_argument('--port',type=int,default=8000);parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    if not 1<=args.port<=65535 or not 1<=args.workers<=16:parser.error('Port or worker count outside supported bounds')
    uvicorn.run('docmind.api.server:ready_app',factory=True,host=args.host,port=args.port,workers=args.workers,
        proxy_headers=False,timeout_worker_healthcheck=SUPERVISOR_TIMEOUT_SECONDS,timeout_keep_alive=IDLE_CONNECTION_SECONDS)


if __name__=='__main__':main()
