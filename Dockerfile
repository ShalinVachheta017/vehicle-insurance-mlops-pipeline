# FROM chooses the base image for this container.
# Here it starts from Python 3.10 on a slim Debian image.
FROM python:3.10-slim-bookworm

# WORKDIR sets the default folder inside the container for next commands.
# If /app does not exist, Docker creates it.
WORKDIR /app

# COPY moves requirements.txt from your project into the container.
# We copy this first so Docker can cache dependency install layers.
COPY requirements.txt /app/requirements.txt

# RUN executes commands while building the image.
# This upgrades pip and installs Python packages from requirements.txt.
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# COPY . /app copies the rest of your project files into the image.
COPY . /app

# EXPOSE documents that the app listens on port 5000 in the container.
EXPOSE 5000

# CMD is the default command when container starts.
# It runs your app entry file.
CMD ["python3", "app.py"]