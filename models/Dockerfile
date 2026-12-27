FROM public.ecr.aws/lambda/python:3.13

RUN pip install --no-cache-dir onnxruntime pillow

ARG MODEL_NAME=waste_classifier_mobilenet_v2.onnx
ENV MODEL_NAME=${MODEL_NAME}

COPY ${MODEL_NAME} ./
COPY ${MODEL_NAME}.data ./

COPY preprocessing.py ./
COPY secure_download.py ./
COPY lambda_function.py ./

CMD ["lambda_function.lambda_handler"]
