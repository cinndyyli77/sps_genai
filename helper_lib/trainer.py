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


def train_gan(model, data_loader, criterion, optimizer,
              device="cpu", epochs=10):
    # WGAN uses Wasserstein losses, so criterion is unused.
    # optimizer contains separate generator and critic optimizers.
    model.to(device)
    opt_gen = optimizer["generator"]
    opt_critic = optimizer["critic"]

    n_critic = 5
    clip_value = 0.01

    for epoch in range(epochs):
        model.train()
        total_critic_loss = 0.0
        total_gen_loss = 0.0

        for real, _ in data_loader:
            real = real.to(device)
            batch_size = real.size(0)

            # Train the critic.
            for _ in range(n_critic):
                noise = torch.randn(
                    batch_size, model.z_dim, 1, 1, device=device
                )
                fake = model.generator(noise).detach()

                loss_critic = (
                    model.critic(fake).mean()
                    - model.critic(real).mean()
                )

                opt_critic.zero_grad()
                loss_critic.backward()
                opt_critic.step()

                with torch.no_grad():
                    for p in model.critic.parameters():
                        p.clamp_(-clip_value, clip_value)

            # Train the generator.
            noise = torch.randn(
                batch_size, model.z_dim, 1, 1, device=device
            )
            fake = model.generator(noise)
            loss_gen = -model.critic(fake).mean()

            opt_gen.zero_grad()
            loss_gen.backward()
            opt_gen.step()

            total_critic_loss += loss_critic.item()
            total_gen_loss += loss_gen.item()

        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Critic loss: {total_critic_loss / len(data_loader):.4f}, "
            f"Generator loss: {total_gen_loss / len(data_loader):.4f}"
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