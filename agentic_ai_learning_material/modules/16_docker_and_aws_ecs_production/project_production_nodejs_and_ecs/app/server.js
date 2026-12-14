'use strict';

const os = require('node:os');
const express = require('express');
const { createClient } = require('redis');

const PORT = Number.parseInt(process.env.PORT || '3000', 10);
// CRITICAL inside Docker & AWS ECS: bind 0.0.0.0 (never 127.0.0.1), otherwise
// host port-mapping (-p) and ALB Target Group health checks cannot reach eth0!
const HOST = process.env.HOST || '0.0.0.0';
const NODE_ENV = process.env.NODE_ENV || 'development';
const APP_VERSION = process.env.APP_VERSION || '1.0.0';
const REDIS_URL = process.env.REDIS_URL || '';
const SHUTDOWN_TIMEOUT_MS = Number.parseInt(process.env.SHUTDOWN_TIMEOUT_MS || '15000', 10);

const app = express();
app.disable('x-powered-by');
app.use(express.json({ limit: '256kb' }));

let isShuttingDown = false;
let redisClient = null;
let redisReady = false;

async function initRedis() {
  if (!REDIS_URL) {
    console.log(JSON.stringify({ level: 'info', msg: 'REDIS_URL not set; running without Redis cache' }));
    return;
  }

  redisClient = createClient({
    url: REDIS_URL,
    socket: {
      reconnectStrategy: (retries) => Math.min(retries * 200, 3000),
    },
  });

  redisClient.on('ready', () => {
    redisReady = true;
    console.log(JSON.stringify({ level: 'info', msg: 'Redis/Valkey connection ready' }));
  });

  redisClient.on('error', (err) => {
    redisReady = false;
    console.error(JSON.stringify({ level: 'error', msg: 'Redis error', error: err.message }));
  });

  redisClient.on('end', () => {
    redisReady = false;
  });

  try {
    await redisClient.connect();
  } catch (err) {
    console.error(JSON.stringify({ level: 'warn', msg: 'Initial Redis connect failed; will retry', error: err.message }));
  }
}

// Liveness endpoint: fast, dependency-free so an upstream Redis blip does not
// cause ALB to kill all API tasks simultaneously. Flips to 503 during SIGTERM drain.
app.get('/health', (_req, res) => {
  if (isShuttingDown) {
    return res.status(503).json({ status: 'draining', pid: process.pid });
  }
  return res.status(200).json({
    status: 'ok',
    pid: process.pid,
    uptimeSeconds: Math.floor(process.uptime()),
  });
});

// Readiness endpoint: verifies external dependencies (Redis/Valkey if configured)
app.get('/ready', async (_req, res) => {
  if (isShuttingDown) {
    return res.status(503).json({ ready: false, reason: 'shutting_down' });
  }

  if (REDIS_URL) {
    if (!redisClient || !redisReady) {
      return res.status(503).json({ ready: false, dependency: 'redis', status: 'disconnected' });
    }
    try {
      const pong = await redisClient.ping();
      if (pong !== 'PONG') {
        return res.status(503).json({ ready: false, dependency: 'redis', status: pong });
      }
    } catch (err) {
      return res.status(503).json({ ready: false, dependency: 'redis', error: err.message });
    }
  }

  return res.status(200).json({
    ready: true,
    redisEnabled: Boolean(REDIS_URL),
    redisConnected: redisReady,
  });
});

// Primary application endpoint
app.get('/', async (_req, res) => {
  let visits = null;
  if (redisClient && redisReady) {
    try {
      visits = await redisClient.incr('api:visit_count');
    } catch (err) {
      console.error(JSON.stringify({ level: 'warn', msg: 'Failed to increment Redis counter', error: err.message }));
    }
  }

  return res.status(200).json({
    service: 'ecs-production-node-api',
    version: APP_VERSION,
    environment: NODE_ENV,
    hostname: os.hostname(),
    pid: process.pid,
    visits,
    timestamp: new Date().toISOString(),
  });
});

const server = app.listen(PORT, HOST, () => {
  console.log(
    JSON.stringify({
      level: 'info',
      msg: `Server listening on http://${HOST}:${PORT}`,
      env: NODE_ENV,
      pid: process.pid,
    })
  );
  void initRedis();
});

// Match or slightly exceed ALB idle timeout (default 60s) to avoid 502 race conditions
server.keepAliveTimeout = 65000;
server.headersTimeout = 66000;

async function gracefulShutdown(signal) {
  if (isShuttingDown) {
    return;
  }
  isShuttingDown = true;
  console.log(JSON.stringify({ level: 'info', msg: `Received ${signal}; draining HTTP connections` }));

  const forceExitTimer = setTimeout(() => {
    console.error(JSON.stringify({ level: 'error', msg: 'Graceful shutdown timed out; forcing exit' }));
    process.exit(1);
  }, SHUTDOWN_TIMEOUT_MS);
  forceExitTimer.unref();

  server.close(async (closeErr) => {
    if (closeErr) {
      console.error(JSON.stringify({ level: 'error', msg: 'Error closing HTTP server', error: closeErr.message }));
    }

    if (redisClient && redisClient.isOpen) {
      try {
        await redisClient.quit();
        console.log(JSON.stringify({ level: 'info', msg: 'Redis client closed cleanly' }));
      } catch (redisErr) {
        console.error(JSON.stringify({ level: 'warn', msg: 'Redis quit error', error: redisErr.message }));
      }
    }

    console.log(JSON.stringify({ level: 'info', msg: 'Shutdown complete; exiting with code 0' }));
    process.exit(closeErr ? 1 : 0);
  });
}

process.on('SIGTERM', () => void gracefulShutdown('SIGTERM'));
process.on('SIGINT', () => void gracefulShutdown('SIGINT'));
