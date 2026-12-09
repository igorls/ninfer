#include "serve/embedding_service.h"

#include "serve/generation_service.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::serve {

EmbeddingService::EmbeddingService(product::ServeOptions options, StartupObserver startup_observer)
    : options_(std::move(options)) {
    options_.launch.engine.purpose          = EnginePurpose::Embedding;
    options_.launch.engine.startup_observer = std::move(startup_observer);
    engine_                                 = std::make_unique<ninfer::Engine>(options_.launch.engine);
    if (engine_->purpose() != EnginePurpose::Embedding) {
        throw std::logic_error("EmbeddingService requires an Engine with EnginePurpose::Embedding");
    }
}

ninfer::EmbeddingResult EmbeddingService::embed(ninfer::EmbeddingRequest request,
                                                const std::function<bool()>& is_cancelled) const {
    try {
        ninfer::CancellationView cancellation;
        if (is_cancelled) { cancellation = ninfer::CancellationView(is_cancelled); }
        return engine_->embed(std::move(request), cancellation);
    } catch (const ninfer::RequestError& exception) {
        ApiError error = request_error_to_api_error(exception);
        if (exception.kind() == ninfer::RequestErrorKind::ContextLengthExceeded) {
            error.param = "input";
        }
        throw ApiException(std::move(error));
    } catch (const std::invalid_argument& exception) {
        ApiError error;
        error.status  = 400;
        error.type    = "invalid_request_error";
        error.message = exception.what();
        throw ApiException(std::move(error));
    }
}

void EmbeddingService::warmup() {
    ninfer::EmbeddingRequest req;
    req.inputs.emplace_back(std::string("warmup"));
    req.truncate  = true;
    req.normalize = true;
    (void)engine_->embed(std::move(req));
}

} // namespace ninfer::serve
