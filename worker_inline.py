from redis import Redis
from rq import Queue, SimpleWorker
import tasks  # ensure tasks are imported so RQ can find them

redis_conn = Redis()
q = Queue('rag_queue', connection=redis_conn)

print("Windows-safe SimpleWorker started. Listening for jobs...")

worker = SimpleWorker([q], connection=redis_conn)
worker.work(with_scheduler=False)
