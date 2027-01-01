FROM docker.io/library/python:3.12.6-alpine3.19

WORKDIR /bot
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY bot.py bot.py
COPY src src

RUN addgroup -g 31541 user
RUN adduser -DH -u 31541 -G user user
RUN chown -R user:user .
USER user

ENTRYPOINT [ "python", "/bot/bot.py" ]

