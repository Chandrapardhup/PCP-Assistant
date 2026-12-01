FROM nginxinc/nginx-unprivileged:alpine

USER root
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY public/ /usr/share/nginx/html/
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh && chown -R 101:101 /usr/share/nginx/html /entrypoint.sh

USER 101

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD wget -qO- http://localhost:8080/nginx-health || exit 1

ENTRYPOINT ["/entrypoint.sh"]
