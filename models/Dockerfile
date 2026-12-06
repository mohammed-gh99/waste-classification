FROM public.ecr.aws/lambda/python:3.13

RUN pip install --no-cache-dir onnxruntime keras-image-helper==0.0.2

ARG MODEL_NAME=waste_classifier_mobilenet_v2.onnx
ENV MODEL_NAME=${MODEL_NAME}

COPY ${MODEL_NAME} ./
COPY ${MODEL_NAME}.data ./

COPY lambda_function.py ./

CMD ["lambda_function.lambda_handler"]
