import torch


def train_model(model, train_loader, criterion, optimizer, device, num_epochs=10):
    model.to(device)

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        epoch_loss = running_loss / len(train_loader)

        print(
            f"Epoch [{epoch + 1}/{num_epochs}], "
            f"Loss: {epoch_loss:.4f}"
        )

    return model


def train_diffusion(
    model, data_loader, criterion, optimizer,
    device="cpu", epochs=10
):
    model.to(device)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_images = 0

        for images, _ in data_loader:
            images = images.to(device)
            loss = model.train_step(
                images, optimizer, criterion
            )

            batch_size = images.size(0)
            total_loss += loss * batch_size
            total_images += batch_size

        if total_images == 0:
            raise ValueError("data_loader contains no images")

        avg_loss = total_loss / total_images
        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Diffusion loss: {avg_loss:.4f}"
        )

    return model
